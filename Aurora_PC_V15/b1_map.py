from b1_check import *
for i in (0,n-1):
 print(i,locate(i))
 p=cv.resize(g(i),(100,30),interpolation=cv.INTER_AREA)
 for row in p:print(''.join(' .:!~+xO#@'[int(v)*10//256] for v in row))
 for lo,hi in ((.02,.12),(.20,.42)):
  _,l,r,_=cv.connectedComponentsWithStats(((z[i]>lo)&(z[i]<hi)).astype('uint8'))
  for j in np.argsort(-r[1:,4])[:6]+1:print(r[j],np.median(z[i][l==j]))
