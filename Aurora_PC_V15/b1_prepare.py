from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'v15_5b_A3_capture.py').read_text('utf-8-sig').replace('40 cm bench','B1 lateral').replace('203,48,227,76','201,40,233,77').replace('A3_40cm','B1_lateral').replace('reported_approx_m=.40','reported_approx_m=None').replace('20261223_100856_098361_probe','20261223_103826_726533_probe').replace('A3 patch','B1 patch').replace('i%100','i%14')
(p/'v15_5b_B1_capture.py').write_text(s,'utf8')
