from pathlib import Path
p=Path(__file__).resolve().parent
s=(p/'v15_5b_B1_capture.py').read_text('utf-8-sig').replace('B1 lateral','B2 axial').replace('B1_lateral','B2_axial').replace('bench_B1_lateral','bench_B2_axial').replace('B1 patch','B2 patch')
(p/'v15_5b_B2_capture.py').write_text(s,'utf8')
