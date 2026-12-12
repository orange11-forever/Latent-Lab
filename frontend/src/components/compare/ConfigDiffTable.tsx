import { RUN_COLORS } from "../EChart";
import type { CompareResult, RunRecord } from "../../types";

export function ConfigDiffTable({
  cmp,
  onOpenRun,
  onCloneRun,
  onStartSweep,
}: {
  cmp: CompareResult;
  onOpenRun: (rid: string) => void;
  onCloneRun: (r: RunRecord) => void;
  onStartSweep?: (r: RunRecord) => void;
}) {
  return (
    <table>
      <thead>
        <tr>
          <th>配置项</th>
          {cmp.runs.map((r, idx) => (
            <th key={r.spec.id}>
              <span
                style={{
                  color: RUN_COLORS[idx % RUN_COLORS.length],
                  marginRight: 4,
                }}
              >
                ■
              </span>
              <a
                href={`#${r.spec.id}`}
                style={{ color: "var(--text)" }}
                onClick={(e) => {
                  e.preventDefault();
                  onOpenRun(r.spec.id);
                }}
              >
                {r.spec.id}
              </a>
              <button
                className="btn sm"
                style={{ marginLeft: 6 }}
                onClick={() => onCloneRun(r)}
                title="基于此配置只改一个条件再跑一次"
              >
                克隆
              </button>
              {onStartSweep && (
                <button
                  className="btn sm"
                  style={{ marginLeft: 4 }}
                  onClick={() => onStartSweep(r)}
                  title="以此运行为基准发起单变量批量扫参"
                >
                  扫参
                </button>
              )}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {cmp.comparison.rows.map((row) => (
          <tr key={row.key} className={row.changed ? "diff" : ""}>
            <td>
              {row.label}
              {row.is_env ? "（环境）" : ""}
            </td>
            {cmp.runs.map((r) => (
              <td key={r.spec.id}>{typeof row.values[r.spec.id] === "object" && row.values[r.spec.id] !== null
                ? JSON.stringify(row.values[r.spec.id]) : String(row.values[r.spec.id] ?? "—")}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
