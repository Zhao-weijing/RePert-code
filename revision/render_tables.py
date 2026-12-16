"""Generate the tabular material in S7-S16 and compare it with the revised typeset rows."""
from pathlib import Path
import re
import pandas as pd
import si_tables

ROOT = Path(__file__).resolve().parent


def s15():
    d = pd.read_csv(ROOT / "Source_Data/F5/S15/results.csv")
    idx = d.set_index(["budget", "method", "scope", "comparison", "metric"])
    rows = [r"& & \multicolumn{2}{c}{All identifiers} & \multicolumn{2}{c}{Distinct groups (S12)} & \multicolumn{2}{c}{Input swaps (S12)} \\",
            r"Inputs & Estimate & $\Delta$PCC & RMSE & $\Delta$PCC & RMSE & Fingerprint & Control \\",r"\midrule"]
    columns = [(scope,"mean",metric) for scope in ("all","S12")
               for metric in ("delta_pcc_gain","rmse_drop")]
    columns += [("S12",name,"delta_pcc_gain") for name in ("fingerprint","control_across")]
    for b in (2,3,4):
        for method in ["PCA","EB","IMR","ReCA"]:
            row = [str(b)+"R",method]
            for col in columns:
                value = idx.loc[(b,method,*col)]
                sign = r"^{\dagger}" if value.low <= 0 <= value.high else ""
                row.append(f"$"+format(value.estimate,".4f")+sign+"$")
            rows.append(" & ".join(row)+r" \\")
    return "\n".join(rows)


def s16():
    d = pd.read_csv(ROOT / "Additional_Data/S16/metrics.csv")
    d = d[d.line=="cell_line_macro"].pivot(index="arm",columns="metric",values="estimate")
    rows = [r"Supervision & $\Delta$PCC & RMSE & Full $r$ & $E$ (dose) & $E$ (plate pair) \\", r"\midrule"]
    for arm, label in zip(["Raw","ReCA-direct","ReCA+Residual"],["Raw","Direct ReCA","ReCA + residual"]):
        row = [label]
        for metric in ["delta_pcc","delta_rmse","full_pcc","specificity_E","exact_plate_pair_E"]:
            v = d.loc[arm,metric]
            s = format(v,".5f" if abs(v)<0.00005 else ".4f")
            row.append("$"+s+"$" if v<0 else s)
        rows.append(" & ".join(row)+r" \\")
    return "\n".join(rows)


def main():
    old = si_tables.generate().split(r"\subsection*{")[1:]
    assert len(old) == 8
    blocks = []
    for i, data in enumerate(old,7):
        tab = re.findall(r"\\begin\{tabular\*\}.*?\\end\{tabular\*\}",data,re.S)
        assert tab
        blocks.append("% S"+str(i)+"\n"+"\n\n".join(tab))
    for num,fmt,body in [(15,"llrrrrrr",s15()),(16,"lrrrrr",s16())]:
        blocks.append("% S"+str(num)+"\n"+r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+fmt+"@{}}\n"
                      +"\\toprule\n"+body+"\n\\bottomrule\n\\end{tabular*}")
    rows = [line.strip() for block in blocks for line in block.splitlines() if "&" in line]
    expected = (ROOT/"typeset_rows.txt").read_text(encoding="utf8").splitlines()
    if rows != expected:
        import difflib
        raise ValueError("\n".join(list(difflib.unified_diff(expected,rows))[:16]))
    (ROOT/"Tables_S7-S16.tex").write_text("\n\n".join(blocks)+"\n",encoding="utf8")
    print(f"S7-S16 OK: {len(rows)} headers and rows agree with the manuscript.")


if __name__ == "__main__":
    main()
