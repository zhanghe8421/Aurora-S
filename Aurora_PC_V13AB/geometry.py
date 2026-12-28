"""All coordinates refer to the rectified camera; +x right, +y down, +z forward."""
import math
import numpy as np


def validate(cal, shape):
    if tuple(shape) != (cal['height'], cal['width']):
        raise ValueError('深度尺寸与本次标定不符')
    p = np.asarray(cal['p1'], dtype=float).reshape(3, 4)
    if (not np.isfinite(p).all() or min(p[0,0], p[1,1]) <= 0 or
        not np.allclose(p[2], [0,0,1,0]) or not np.allclose(p[[0,1,0,1],[1,0,3,3]], 0)):
        raise ValueError('不支持的校正投影矩阵 P1')
    return p[0,0], p[1,1], p[0,2], p[1,2]


def to_pixel(event_x, event_y, box, shape):
    x,y,w,h = box
    if not (x <= event_x < x+w and y <= event_y < y+h):
        return None
    return int((event_x-x)*shape[1]/w), int((event_y-y)*shape[0]/h)


def measure(depth, cal, uv):
    fx,fy,cx,cy = validate(cal, depth.shape)
    u,v = uv
    h,w = depth.shape
    out = dict(u=u,v=v,valid=False,reason='',coverage=0.,spread_m=None)
    def reject(msg):
        return dict(out, reason=msg)
    if not (0<=u<w and 0<=v<h): return reject('像素越界')
    block = depth[max(0,v-2):v+3, max(0,u-2):u+3]
    values = block[np.isfinite(block) & (block>0)].astype(float)
    out['coverage'] = float(values.size/block.size)
    if not np.isfinite(depth[v,u]) or depth[v,u]<=0: return reject('中心无深度，换个位置')
    if values.size<9 or out['coverage']<0.60: return reject('有效深度不足')
    low,z,high = map(float,np.percentile(values,[10,50,90]))
    out['spread_m'] = high-low
    if high-low > max(.04,.08*z) or abs(float(depth[v,u])-z) > max(.025,.05*z):
        return reject('疑似跨越边缘或深度跳变')
    x,y = float((u-cx)*z/fx),float((v-cy)*z/fy)
    return dict(out,valid=True,x_m=x,y_m=y,z_m=z,range_m=math.hypot(x,y,z),
                az_deg=math.degrees(math.atan2(x,z)),
                el_deg=math.degrees(math.atan2(-y,math.hypot(x,z))))


def compare(m, ref):
    if not ref.strip(): return {}
    try: nominal = float(ref)
    except ValueError: nominal = 0
    if not math.isfinite(nominal) or nominal<=0: raise ValueError('请输入正数，单位为米')
    out = dict(reference_z_m=nominal)
    if m['valid']: out.update(error_z_m=m['z_m']-nominal)
    return out
