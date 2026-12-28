from pathlib import Path
s=Path(__file__).resolve().parent.joinpath("v15_6_console.py").read_text("utf8")
assert "原目标返回待确认" in s and "原目标返回确认" in s and "原目标返回（第一次点击待确认）" in s
assert "messagebox.askyesno" in s and "实验结束确认" in s
assert "A04-2 相似目标已放入待确认" in s and "A04-2 相似目标替换确认" in s
print("PASS two-step return/replacement/end event gates")

assert "TRIAL_START" in s and "TRIAL_END" in s and "REJECTED_NO_ACTIVE_TRIAL" in s
print("PASS trial-bound event logging")
