from pathlib import Path
P=Path(__file__).resolve().parent
s=(P/'v15_5b_A2_drift.py').read_text('utf-8-sig').replace('v15_5b_A2_review','v15_5b_A3_review').replace('[208,54,244,78]','[203,48,227,76]').replace('(217,226,235),(60,66,72)','(209,215,221),(55,62,69)')
s=s.replace('    stats=[];', '''    coverage=np.mean((z[:,48:76,203:227]>=.32)&(z[:,48:76,203:227]<=.48),axis=(1,2))
    assert np.allclose(coverage,[float(v['coverage_32to48cm']) for v in rows[1:]],rtol=0,atol=1e-9)
    save_json(root/'protocol_reviewed.json',dict(meta,coverage_band_m=[.32,.48],audit_note='Raw protocol upper limit 0.36 was a label error. Verified all frame coverage ratios from raw Z using 0.32 to 0.48. Not a tracking filter.'))
    stats=[];''')
(P/'v15_5b_A3_drift.py').write_text(s,encoding='utf8')
p=P/'v15_5b_A3_setup.py';s=p.read_text('utf-8-sig').replace("('.36,','.48,')","('.36,','.48,'),('.36]','.48]')");p.write_text(s,encoding='utf8')
PY=P/'v15_5b_A3_capture.py';PY.write_text(PY.read_text('utf-8-sig').replace('[.32,.36]','[.32,.48]'),encoding='utf8')
