import React from 'react';

const AFFECT_META = [
  { key: 'concentrating', telKey: 'prob_concentrating', label: 'Tập trung (Flow)', color: '#059669' },
  { key: 'confused', telKey: 'prob_confused', label: 'Bối rối (Confused)', color: '#d97706' },
  { key: 'frustrated', telKey: 'prob_frustrated', label: 'Ức chế (Frustrated)', color: '#dc2626' },
  { key: 'bored', telKey: 'prob_bored', label: 'Chán nản (Bored)', color: '#64748b' },
];

export default function StudentModal({ student, onClose }) {
  if (!student) return null;

  const tel = student.telemetry || {};
  const affect = student.affect || {};
  const isStruggling = typeof tel.step_feedback === 'string' && tel.step_feedback.includes('Còn vướng');

  return (
    <div className="modal-overlay">
      <div className="modal-card" style={{ maxHeight: "90vh", overflowY: "auto" }}>
        <div className="modal-header">
          <div className="modal-title">{student.display_name || `Sinh viên ${student.id}`}</div>
          <button className="modal-close-btn" onClick={onClose}>&times;</button>
        </div>

        {student.activityStatus && (
          <div style={{
            marginBottom: "14px",
            padding: "10px 12px",
            borderRadius: "8px",
            color: isStruggling ? "#b45309" : "#047857",
            background: isStruggling ? "#fffbeb" : "#ecfdf5",
            border: `1px solid ${isStruggling ? "#fde68a" : "#a7f3d0"}`,
            fontSize: "0.82rem"
          }}>
            Hoạt động LMS gần nhất: <strong>{student.activityStatus}</strong>
          </div>
        )}

        <div style={{
          marginBottom: "14px",
          padding: "8px 12px",
          borderRadius: "8px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          fontSize: "0.76rem",
          background: student.semantic_active ? "#ecfdf5" : "#f8fafc",
          border: `1px solid ${student.semantic_active ? "#a7f3d0" : "#e2e8f0"}`,
          color: "#0f172a"
        }}>
          <span>Mô hình theo dõi tri thức (DKT):</span>
          <strong style={{ color: student.semantic_active ? "#047857" : (student.dkt_active ? "#1d4ed8" : "#64748b") }}>
            {student.semantic_active
              ? `Semantic-GRU-DKT (384D · ${student.embed_provider || tel.embed_provider || 'cached'})`
              : (student.dkt_active ? "GRU-DKT (128D)" : "Baseline Prior")}
          </strong>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px", marginBottom: "16px" }}>
          <div className="meta-item">
            <div className="label">Mức độ hiểu bài (Mastery)</div>
            <div className="val" style={{ fontSize: "1.15rem", color: "var(--color-success)" }}>
              {(student.mastery * 100).toFixed(1)}%
            </div>
          </div>
          <div className="meta-item">
            <div className="label">Độ tập trung (Attention)</div>
            <div className="val" style={{ fontSize: "1.15rem", color: "var(--primary-glow)" }}>
              {(student.attention * 100).toFixed(1)}%
            </div>
          </div>
          <div className="meta-item">
            <div className="label">Mức độ mệt mỏi (Fatigue)</div>
            <div className="val" style={{ fontSize: "1.15rem", color: "var(--color-warning)" }}>
              {(student.fatigue * 100).toFixed(1)}%
            </div>
          </div>
          <div className="meta-item">
            <div className="label">Vị trí chỗ ngồi</div>
            <div className="val">Hàng {student.row} - Cột {student.col}</div>
          </div>
        </div>

        <div style={{ marginBottom: "16px", padding: "12px", borderRadius: "10px", background: "#f8fafc", border: "1px solid #e2e8f0" }}>
          <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "#0f172a", marginBottom: "10px" }}>
            Hành Vi &amp; Bước Giải ITS (Nhóm 7 &amp; 8)
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "8px", fontSize: "0.74rem" }}>
            <div>
              <span style={{ color: "var(--text-dim)", display: "block" }}>Click đầu</span>
              <strong>{Number.isFinite(tel.first_click_ms) ? `${(tel.first_click_ms / 1000).toFixed(1)}s` : "—"}</strong>
            </div>
            <div>
              <span style={{ color: "var(--text-dim)", display: "block" }}>Lần chọn / thử</span>
              <strong>{tel.attempts ?? "—"}</strong>
            </div>
            <div>
              <span style={{ color: "var(--text-dim)", display: "block" }}>Gợi ý bước</span>
              <strong>{tel.hints_used ?? 0}</strong>
            </div>
            <div>
              <span style={{ color: "var(--text-dim)", display: "block" }}>Bước giải ITS</span>
              <strong style={{ color: isStruggling ? "#d97706" : "#0f172a" }}>
                {tel.step_feedback || (tel.step_error_rate !== undefined ? `Err ${(tel.step_error_rate * 100).toFixed(0)}%` : "—")}
              </strong>
            </div>
            <div>
              <span style={{ color: "var(--text-dim)", display: "block" }}>Cursor Jitter</span>
              <strong>{tel.cursor_jitter !== undefined ? Number(tel.cursor_jitter).toFixed(2) : "—"}</strong>
            </div>
            <div>
              <span style={{ color: "var(--text-dim)", display: "block" }}>OULAD VLE Clicks</span>
              <strong>{tel.vle_clicks ?? "—"}</strong>
            </div>
          </div>
        </div>

        <div style={{ marginBottom: "16px", padding: "12px", borderRadius: "10px", background: "#f8fafc", border: "1px solid #e2e8f0" }}>
          <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "#0f172a", marginBottom: "10px" }}>
            Cảm Xúc Baker-Ryan (Nhóm 3 · Phi Camera)
          </div>
          <div style={{ display: "grid", gap: "7px" }}>
            {AFFECT_META.map(item => {
              const rawVal = tel[item.telKey] ?? affect[item.key] ?? 0;
              const pct = Math.min(100, Math.max(0, Number(rawVal) * 100));
              return (
                <div key={item.key} style={{ display: "grid", gridTemplateColumns: "135px 1fr 42px", gap: "8px", alignItems: "center", fontSize: "0.73rem" }}>
                  <span style={{ color: "#334155", fontWeight: 500 }}>{item.label}</span>
                  <div style={{ height: "6px", borderRadius: "999px", background: "#e2e8f0", overflow: "hidden" }}>
                    <div style={{ width: `${pct.toFixed(1)}%`, height: "100%", background: item.color, borderRadius: "999px" }} />
                  </div>
                  <strong style={{ textAlign: "right", fontFamily: "'JetBrains Mono', monospace", color: "#0f172a" }}>
                    {pct.toFixed(0)}%
                  </strong>
                </div>
              );
            })}
          </div>
        </div>

        {student.state_snapshot && <details style={{ marginBottom: "16px", padding: "12px", border: "1px solid var(--border-subtle)", borderRadius: "10px", background: "#f8fafc" }}>
          <summary style={{ cursor: "pointer", color: "var(--primary-glow)", fontSize: "0.8rem", fontWeight: 600 }}>
            Vector trạng thái {student.state_snapshot.dimension} chiều · {Object.values(student.state_snapshot.provenance || {}).filter(source => source !== "prior").length} chiều từ dữ liệu hoặc suy ra
          </summary>
          <div style={{ display: "grid", gridTemplateColumns: "1fr auto auto", gap: "5px 12px", maxHeight: "220px", overflowY: "auto", marginTop: "12px", fontSize: "0.7rem", fontFamily: "'JetBrains Mono', monospace", color: "#334155" }}>
            {student.state_snapshot.feature_names.map((name, index) => <React.Fragment key={name}>
              <span>{name}</span>
              <strong style={{ color: "#0f172a" }}>{Number(student.state_snapshot.values[index]).toFixed(3)}</strong>
              <span title={student.state_snapshot.provenance_details?.[name]?.source || ""} style={{ color: "var(--text-dim)" }}>
                {student.state_snapshot.provenance[name] === "prior" ? "prior" : student.state_snapshot.provenance[name] === "derived" ? "suy ra" : student.state_snapshot.provenance[name] === "simulated" ? "mô phỏng" : "quan sát"}
              </span>
            </React.Fragment>)}
          </div>
        </details>}

        <h4 style={{ fontSize: "0.85rem", marginBottom: "10px", color: "#0f172a", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span>Nhật Ký Toàn Bộ Câu Đã Làm</span>
          <small style={{ color: "#007a87", fontWeight: 700, fontSize: "0.75rem" }}>
            {(() => {
              const logs = student.recentLogs || [];
              const graded = logs.filter(l => l.ans === "Correct" || l.ans === "Incorrect");
              if (!graded.length) return `${logs.length} mục`;
              const ok = graded.filter(l => l.ans === "Correct").length;
              return `Đúng ${ok}/${graded.length} câu`;
            })()}
          </small>
        </h4>
        <div style={{ background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: "8px", padding: "10px", fontFamily: "'JetBrains Mono', monospace", fontSize: "0.72rem", lineHeight: 1.6, color: "#334155", maxHeight: "220px", overflowY: "auto" }}>
          {(student.recentLogs || [
            { q: "q10428 (Algebra)", ans: "Correct (b)", elapsed: "18s" },
            { q: "q10429 (Functions)", ans: student.mastery > 0.4 ? "Correct (a)" : "Incorrect (c)", elapsed: "35s" }
          ]).map((log, idx) => (
              <div key={idx}>
                &gt; [{log.q}] • Kết quả: <span style={{ color: log.ans.includes('Correct') || log.ans.includes('Đã hiểu') ? '#059669' : log.ans === 'Incorrect' ? '#dc2626' : '#d97706', fontWeight: 600 }}>{log.ans}</span> • tổng {log.elapsed}{log.firstClick ? ` • click đầu ${log.firstClick}` : ''}
            </div>
          ))}
        </div>

        <div style={{ marginTop: "20px", display: "flex", justifyContent: "flex-end" }}>
          <button className="btn btn-primary" onClick={onClose}>Đóng</button>
        </div>
      </div>
    </div>
  );
}
