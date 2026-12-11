import React from 'react';

export default function StudentModal({ student, onClose }) {
  if (!student) return null;

  return (
    <div className="modal-overlay">
      <div className="modal-card">
        <div className="modal-header">
          <div className="modal-title">{student.display_name || `Sinh viên ${student.id}`}</div>
          <button className="modal-close-btn" onClick={onClose}>&times;</button>
        </div>

        {student.activityStatus && <div style={{ marginBottom: "16px", padding: "10px 12px", borderRadius: "8px", color: "#047857", background: "#ecfdf5", border: "1px solid #a7f3d0", fontSize: "0.82rem" }}>
          Hoạt động LMS gần nhất: <strong>{student.activityStatus}</strong>
        </div>}

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px", marginBottom: "20px" }}>
          <div className="meta-item">
            <div className="label">Mức độ hiểu bài (Mastery)</div>
            <div className="val" style={{ fontSize: "1.2rem", color: "var(--color-success)" }}>
              {(student.mastery * 100).toFixed(1)}%
            </div>
          </div>
          <div className="meta-item">
            <div className="label">Độ tập trung (Attention)</div>
            <div className="val" style={{ fontSize: "1.2rem", color: "var(--primary-glow)" }}>
              {(student.attention * 100).toFixed(1)}%
            </div>
          </div>
          <div className="meta-item">
            <div className="label">Mức độ mệt mỏi (Fatigue)</div>
            <div className="val" style={{ fontSize: "1.2rem", color: "var(--color-warning)" }}>
              {(student.fatigue * 100).toFixed(1)}%
            </div>
          </div>
          <div className="meta-item">
            <div className="label">Vị trí chỗ ngồi</div>
            <div className="val">Hàng {student.row} - Cột {student.col}</div>
          </div>
        </div>

        {student.state_snapshot && <details style={{ marginBottom: "18px", padding: "12px", border: "1px solid var(--border-subtle)", borderRadius: "10px", background: "#f8fafc" }}>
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

        <h4 style={{ fontSize: "0.85rem", marginBottom: "10px", color: "#0f172a" }}>Nhật Ký Tương Tác Gần Nhất (EdNet KT1 Log)</h4>
        <div style={{ background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: "8px", padding: "10px", fontFamily: "'JetBrains Mono', monospace", fontSize: "0.72rem", lineHeight: 1.6, color: "#334155", maxHeight: "120px", overflowY: "auto" }}>
          {(student.recentLogs || [
            { q: "q10428 (Algebra)", ans: "Correct (b)", elapsed: "18s" },
            { q: "q10429 (Functions)", ans: student.mastery > 0.4 ? "Correct (a)" : "Incorrect (c)", elapsed: "35s" }
          ]).map((log, idx) => (
              <div key={idx}>
                &gt; [{log.q}] • Kết quả: <span style={{ color: log.ans.includes('Correct') ? '#059669' : log.ans === 'Incorrect' ? '#dc2626' : '#d97706', fontWeight: 600 }}>{log.ans}</span> • tổng {log.elapsed}{log.firstClick ? ` • click đầu ${log.firstClick}` : ''}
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
