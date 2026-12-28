"""Win64 SDK 2.2.0: temporary depth subscription only."""
import ctypes as C
from pathlib import Path
import time
import numpy as np
from geometry import validate
ROOT=Path(__file__).resolve().parent
U,I,H,B,F,D,P,L=C.c_uint32,C.c_int32,C.c_uint16,C.c_char,C.c_float,C.c_double,C.c_void_p,C.c_uint64
ref=C.byref
class Conn(C.Structure): _fields_=[('proto',B*16),('ip',B*64),('port',H)]
class Server(C.Structure): _fields_=[('conns',Conn*8),('count',U)]
class Info(C.Structure): _fields_=[('model',H*3),('version',B*32),('date',B*16),('time',B*16),('sn',B*16),('name',B*16),('hw',L),('sense',L),('sw',L),('uptime',L)]
class Desc(C.Structure): _fields_=[(k,U) for k in ('width','height','stride','format','size')]
class Pair(C.Structure): _fields_=[('ts',L),('stereo',U),('left',Desc),('right',Desc)]
class PairBuf(C.Structure): _fields_=[('l',P),('r',P),('nl',L),('nr',L)]
class Frame(C.Structure):_fields_=[('ts',L),('desc',Desc)]
class Buf(C.Structure):_fields_=[('ptr',P),('n',L)]
class Depth(C.Structure):_fields_=[('fps',F)]+[(k,I) for k in ('skip','width','height','cam','precision_supported','confidence_supported','threshold')]
class DepthCal(C.Structure):_fields_=[('width',U),('height',U),('max_disp',U),('r1',D*9),('p1',D*12),('q',D*16)]

def bind():
    if C.sizeof(P)!=8: raise RuntimeError('需要 64 位 Python')
    lib=C.CDLL(str(ROOT/'slamtec_aurora_remote_sdk.dll'))
    def fn(name, result, *args):
        f=getattr(lib,'slamtec_aurora_sdk_'+name)
        f.argtypes=list(args); f.restype=result
        return f
    ptr=C.POINTER; ctl='controller_'; data='dataprovider_'
    return dict(create=fn('create_session',P,P,L,P,ptr(I)), release=fn('release_session',None,P),
        connect=fn(ctl+'connect',I,P,ptr(Server)),disconnect=fn(ctl+'disconnect',None,P),
        subscribe=fn(ctl+'set_enhanced_imaging_subscription',I,P,U,I),
        info=fn(data+'get_last_device_basic_info',I,P,ptr(Info),ptr(L)),
        calib=fn(data+'get_stereo_depth_calibration',I,P,ptr(DepthCal)),
        preview=fn(data+'peek_camera_preview_image',I,P,L,ptr(Pair),ptr(PairBuf),I),
        depth=fn(data+'depthcam_peek_frame',I,P,I,ptr(Frame),ptr(Buf)),
        rect=fn(data+'depthcam_peek_related_rectified_image',I,P,L,ptr(Frame),ptr(Buf)))


def unpack(d, buf, is_depth=False):
    if (is_depth and d.format!=3) or (not is_depth and d.format not in (0,1)):
        raise ValueError(f'不支持的图像格式 {d.format}')
    h,w=d.height,d.width
    px={3:4,1:3,0:1}[d.format]
    if not (h and w and w*px<=d.stride and (h-1)*d.stride+w*px<=d.size<=len(buf)):
        raise ValueError('图像缓存长度或行跨度异常')
    if d.format==3: return np.ndarray((h,w),np.float32,buf,strides=(d.stride,4)).copy()
    if d.format==0: return np.ndarray((h,w),np.uint8,buf,strides=(d.stride,1)).copy()
    # SDK C++ RemoteImage::toMat and depthcam_view use BGR. Tk/Pillow expect RGB.
    return np.ndarray((h,w,3),np.uint8,buf,strides=(d.stride,3,1))[:,:,::-1].copy()


def matched(depth_ts,rect_ts,depth,rgb,cal):
    if not depth_ts or depth_ts!=rect_ts: raise ValueError('时间戳不匹配')
    if depth.shape!=rgb.shape[:2]: raise ValueError('校正图与深度图尺寸不一致')
    validate(cal,depth.shape)
    return (depth_ts,rgb,depth,cal)


def capture(ip,stop,emit,api=None):
    sdk=api if api is not None else bind()
    err=I(); session=sdk['create'](None,0,None,ref(err))
    if not session: raise RuntimeError(f'SDK 初始化失败 {err.value}')
    connected=False
    try:
        server=Server();server.count=1;server.conns[0]=Conn(b'tcp',ip.encode('ascii'),7447)
        rc=sdk['connect'](session,ref(server))
        if rc: raise RuntimeError(f'连接失败 {rc}，请检查网线与网段')
        connected=True; emit('status','已连接，等待读取标定')
        if stop.wait(1.5): return
        info=Info(); ts=L()
        if sdk['info'](session,ref(info),ref(ts))==0:
            emit('device',f"{info.name.decode(errors='replace')}   /   {info.version.decode(errors='replace')}")
        rc=sdk['subscribe'](session,1,1)
        if rc: raise RuntimeError(f'深度订阅失败 {rc}')
        dc=DepthCal(); deadline=time.monotonic()+6
        while True:
            rc=sdk['calib'](session,ref(dc))
            if not rc and dc.width and dc.height: break
            if time.monotonic()>deadline: raise RuntimeError(f'实时标定不可用 {rc}')
            if stop.wait(.2):return
        cal={k:list(getattr(dc,k)) if isinstance(getattr(dc,k),C.Array) else getattr(dc,k) for k,_ in dc._fields_}
        validate(cal,(dc.height,dc.width));emit('calibration',cal)
        size=8*1024*1024
        l,r,dep,img=[C.create_string_buffer(size) for _ in range(4)]
        pair=Pair(); pb=PairBuf(C.addressof(l),C.addressof(r),size,size)
        fd,fr=Frame(),Frame(); bd,br=Buf(C.addressof(dep),size),Buf(C.addressof(img),size)
        last_raw=last_depth=last_rect=0; start=time.monotonic();raw_at=depth_at=aligned_at=start
        emit('status','等待双目与同戳深度')
        while not stop.is_set():
            now=time.monotonic()
            rc=sdk['preview'](session,0,ref(pair),ref(pb),1)
            if not rc and pair.ts>last_raw and pair.stereo and pair.left.size and pair.right.size:
                emit('preview',(pair.ts,unpack(pair.left,l),unpack(pair.right,r)))
                last_raw=pair.ts;raw_at=now
            rc=sdk['depth'](session,0,ref(fd),ref(bd))
            if not rc and fd.ts and fd.ts>=last_depth and fd.ts!=last_rect:
                if fd.ts!=last_depth:
                    last_depth=fd.ts;depth_at=now;emit('depth',fd.ts)
                rc=sdk['rect'](session,fd.ts,ref(fr),ref(br))
                if not rc and fr.ts==fd.ts:
                    emit('aligned',matched(fd.ts,fr.ts,unpack(fd.desc,dep,True),unpack(fr.desc,img),cal))
                    last_rect=fd.ts;aligned_at=now
            if now-min(raw_at,depth_at,aligned_at)>7:
                missing='双目' if now-raw_at>7 else ('深度' if now-depth_at>7 else '同戳校正图')
                raise RuntimeError(missing+'超时，请检查设备后重连')
            stop.wait(.014)
    finally:
        try:
            if connected:sdk['disconnect'](session)
        finally: sdk['release'](session)

