from pathlib import Path
root=Path(__file__).resolve().parent
for item in ['capture','review','video']:
    src=(root/f'v15_5b_A2_{item}.py').read_text('utf-8-sig')
    pairs=[('30 cm','40 cm'),('A2','A3'),('30cm','40cm'),('(208,54,244,78)','(203,48,227,76)'),('reported_approx_m=.30','reported_approx_m=.40'),('20261223_085740_843455_probe','20261223_100856_098361_probe'),('coverage_24to36cm','coverage_32to48cm'),('.24,','.32,'),('.36,','.48,'),('.36]','.48]'),('crop>=.24','crop>=.32'),('crop<=.36','crop<=.48'),('.20<=fixed','.25<=fixed'),('<=.45','<=.60'),('.50,','.60,'),('<24','<32'),('24–36','32–48'),('36–50','48–60'),('≥50','≥60'),('24-36','32-48'),('36-50','48-60'),('>=50','>=60')]
    for k,v in pairs:src=src.replace(k,v)
    compile(src,item,'exec');(root/f'v15_5b_A3_{item}.py').write_text(src,encoding='utf8')
