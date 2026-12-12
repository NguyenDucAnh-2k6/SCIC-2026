import React from 'react';

export default function RecommendationCard({
  recommendation,
  activeDecision,
  isInferring = false,
  inferenceLogs = [],
  onTeacherDecision,
  onOpenModifyModal,
  onRequestNextRecommendation
}) {
  const rec = recommendation || {
    recommended_action: "...",
    planned_duration_s: 300,
    evidence_level: "cql_offline_policy",
    coverage: 0.0,
    uncertainty: 1.0,
    explanation: "Đang nạp lớp học và chạy mô hình GRU-DKT + Offline RL...",
    latency_ms: 0.0,
    q_values: {},
    model_info: {},
  };

  const getPolicyBadge = () => {
    if (rec.evidence_level === "heuristic_fallback") {
      return { text: "Safe Fallback Rule", color: "#d97706" };
    }
    if (rec.evidence_level === "inverse_rl_policy") {
      return { text: "Inverse RL (MaxEnt Expert)", color: "#7c3aed" };
    }
    return { text: "CQL Offline Policy", color: "var(--primary-glow)" };
  };

  const badge = getPolicyBadge();
  const isWaitingForFirstRec = !recommendation;
  const contentBlurClass = isInferring || isWaitingForFirstRec ? "infer-blur" : "infer-reveal";
  const logsToShow = inferenceLogs.length > 0 ? inferenceLogs : (rec.inference_steps || []);
  const qEntries = Object.entries(rec.q_values || {});

  // Khi buổi học đã hoàn tất
  if (rec.is_completed || rec.evidence_level === "session_completed") {
    return (
      <div className="glass-box ai-card" style={{ borderColor: "#c4b5fd" }}>
        <div className="ai-card-badge" style={{ background: "#f3e8ff", borderColor: "#ddd6fe", color: "#6d28d9" }}>
          <svg width="14" height="14" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M5 13l4 4L19 7" />
          </svg>
          Buổi Học Đã Hoàn Tất
        </div>
        <div className="ai-action-hero">
          <div className="ai-action-name" style={{ color: "#6d28d9", fontSize: "1.4rem" }}>
            KẾT THÚC PHIÊN HỌC
          </div>
          <div className="ai-action-duration" style={{ background: "#f3e8ff", borderColor: "#ddd6fe", color: "#6d28d9" }}>
            Hoàn tất
          </div>
        </div>
        <div className="ai-explanation" style={{ borderLeft: "3px solid #7c3aed", background: "#faf5ff" }}>
          {rec.explanation || "Buổi học đã hoàn tất trọn vẹn! Mô hình số đã lưu lại toàn bộ diễn biến năng lực và độ mệt mỏi của học sinh."}
        </div>
      </div>
    );
  }

  // Nếu giáo viên đã phê duyệt và hành động đang được thực thi
  if (activeDecision && activeDecision.isExecuting) {
    const isAccepted = activeDecision.status === "ACCEPTED";
    return (
      <div className="glass-box ai-card" style={{ borderColor: isAccepted ? "#6ee7b7" : "#93c5fd" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", flexWrap: "wrap", marginBottom: "8px" }}>
          <div className="ai-card-badge" style={{ marginBottom: 0, background: isAccepted ? "#ecfdf5" : "#eff6ff", borderColor: isAccepted ? "#a7f3d0" : "#bfdbfe", color: isAccepted ? "#047857" : "#1d4ed8" }}>
            <svg width="14" height="14" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M5 13l4 4L19 7" />
            </svg>
            {isAccepted ? "Đã Phê Duyệt & Đang Thực Thi" : "Đã Điều Chỉnh & Đang Thực Thi"}
          </div>
          {isInferring && (
            <span className="infer-status-pill">
              <span className="infer-spinner" />
              Đang suy luận...
            </span>
          )}
        </div>

        <div className={`ai-action-hero ${contentBlurClass}`}>
          <div className="ai-action-name" style={{ color: isAccepted ? "#047857" : "#1d4ed8" }}>
            {activeDecision.action.toUpperCase()}
          </div>
          <div className="ai-action-duration">
            {activeDecision.elapsed !== undefined && activeDecision.elapsed > 0 ? `${activeDecision.elapsed} / ${activeDecision.duration} Phút` : `${activeDecision.duration} Phút`}
          </div>
        </div>

        <div className={`ai-explanation ${contentBlurClass}`} style={{ borderLeft: `3px solid ${isAccepted ? '#059669' : '#2563eb'}`, background: isAccepted ? '#ecfdf5' : '#eff6ff' }}>
          Lớp học đang thực thi hoạt động <strong>{activeDecision.action.toUpperCase()}</strong> ({activeDecision.duration} phút) theo quyết định của giáo viên. Các mô hình mạng nơ-ron đang theo dõi phản ứng năng lực của sinh viên.
        </div>

        <div className={`evidence-meta ${contentBlurClass}`}>
          <div className="meta-item">
            <div className="label">Trạng thái lớp</div>
            <div className="val" style={{ color: "var(--color-success)", fontWeight: 700 }}>Đang diễn ra</div>
          </div>
          <div className="meta-item">
            <div className="label">Cơ chế quyết định</div>
            <div className="val" style={{ color: badge.color, fontWeight: 600 }}>{badge.text}</div>
          </div>
          <div className="meta-item">
            <div className="label">Độ phủ quan sát</div>
            <div className="val">{((rec.coverage || 0) * 100).toFixed(1)}% (Tin cậy)</div>
          </div>
          <div className="meta-item">
            <div className="label">Độ trễ phản hồi</div>
            <div className="val">{rec.latency_ms ?? "—"} ms</div>
          </div>
        </div>

        {logsToShow.length > 0 && (
          <div className="inference-log-box" style={{ marginBottom: "14px" }}>
            {logsToShow.slice(-5).map((line, idx) => (
              <div key={idx} className={isInferring && idx === logsToShow.slice(-5).length - 1 ? "log-line-active" : ""}>
                &gt; {line}
              </div>
            ))}
          </div>
        )}

        <div className="teacher-actions-group">
          <button
            className="btn btn-primary"
            style={{ width: "100%", justifyContent: "center", padding: "12px", background: "linear-gradient(135deg, #0ea5e9, #3b82f6)" }}
            onClick={onRequestNextRecommendation}
            disabled={isInferring}
          >
            <svg width="18" height="18" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M13 10V3L4 14h7v7l9-11h-7z" />
            </svg>
            {isInferring ? "Đang Suy Luận..." : "Xin Khuyến Nghị Bước Kế Tiếp"}
          </button>

          <div className="teacher-actions-buttons">
            <button className="btn btn-glass" style={{ width: "100%", justifyContent: "center" }} onClick={onOpenModifyModal} disabled={isWaitingForFirstRec}>
              <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z" />
              </svg>
              Đổi Sang Hoạt Động Khác
            </button>
          </div>
        </div>
      </div>
    );
  }

  // Trạng thái chờ giáo viên ra quyết định (AI đề xuất mới)
  return (
    <div className="glass-box ai-card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", flexWrap: "wrap", marginBottom: "8px" }}>
        <div className="ai-card-badge" style={{ marginBottom: 0 }}>
          <svg width="14" height="14" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M13 10V3L4 14h7v7l9-11h-7z" />
          </svg>
          Hệ Thống Trợ Lý AI Khuyến Nghị
        </div>
        {(isInferring || isWaitingForFirstRec) && (
          <span className="infer-status-pill">
            <span className="infer-spinner" />
            Đang suy luận...
          </span>
        )}
      </div>

      <div className={`ai-action-hero ${contentBlurClass}`}>
        <div className="ai-action-name">{rec.recommended_action || "groupwork"}</div>
        <div className="ai-action-duration">{Math.round((rec.planned_duration_s || 600) / 60)} Phút</div>
      </div>

      <div className={`ai-explanation ${contentBlurClass}`}>
        {rec.explanation}
      </div>

      {qEntries.length > 0 && (
        <div className={`q-values-strip ${contentBlurClass}`} title="Giá trị Q(x_t, a) trực tiếp từ mạng Neural RL">
          {qEntries.map(([act, qVal]) => (
            <span key={act} className={`q-chip ${act === rec.recommended_action ? "best" : ""}`}>
              Q({act})={Number(qVal).toFixed(2)}
            </span>
          ))}
        </div>
      )}

      <div className={`evidence-meta ${contentBlurClass}`}>
        <div className="meta-item">
          <div className="label">Cơ chế quyết định</div>
          <div className="val" style={{ color: badge.color, fontWeight: "600" }}>
            {badge.text}
            {rec.model_info?.rl_track && rec.model_info.rl_track !== "none" && (
              <span style={{ display: "block", fontSize: "0.7rem", color: "#64748b", fontWeight: 500 }}>
                Track: {rec.model_info.rl_track}{rec.model_info.rl_is_fallback ? " (fallback)" : " (Semantic RL)"}
              </span>
            )}
          </div>
        </div>
        <div className="meta-item">
          <div className="label">DKT State Estimator</div>
          <div className="val" style={{ color: (rec.model_info?.semantic_dkt_active || rec.model_info?.dkt_active) ? "var(--color-success)" : "var(--color-warning)" }}>
            {rec.model_info?.semantic_dkt_active
              ? `Semantic-GRU (${rec.model_info.semantic_students_count || 1} SV) + GRU`
              : (rec.model_info?.semantic_dkt_loaded
                  ? `GRU 128D · Semantic Sẵn sàng (${rec.model_info.embed_provider || rec.model_info.embed_mode || '384D'})`
                  : (rec.model_info?.dkt_active ? "GRU-DKT (128D)" : "Fallback"))}
          </div>
        </div>
        <div className="meta-item">
          <div className="label">Độ phủ quan sát</div>
          <div className="val">{((rec.coverage || 0) * 100).toFixed(1)}% (Tin cậy)</div>
        </div>
        <div className="meta-item">
          <div className="label">Độ trễ phản hồi</div>
          <div className="val">{rec.latency_ms ?? "—"} ms</div>
        </div>
      </div>

      {logsToShow.length > 0 && (
        <div className="inference-log-box" style={{ marginBottom: "14px" }}>
          {logsToShow.slice(-6).map((line, idx) => (
            <div key={idx} className={isInferring && idx === logsToShow.slice(-6).length - 1 ? "log-line-active" : ""}>
              &gt; {line}
            </div>
          ))}
        </div>
      )}

      <div className="teacher-actions-group">
        <button
          className="btn btn-success"
          style={{ width: "100%", justifyContent: "center", padding: "12px" }}
          onClick={() => onTeacherDecision("ACCEPTED")}
          disabled={isWaitingForFirstRec || isInferring}
        >
          <svg width="18" height="18" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M5 13l4 4L19 7" />
          </svg>
          Chấp Nhận Khuyến Nghị (Accept)
        </button>

        <div className="teacher-actions-buttons">
          <button className="btn btn-glass" style={{ justifyContent: "center" }} onClick={onOpenModifyModal} disabled={isWaitingForFirstRec || isInferring}>
            <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z" />
            </svg>
            Điều Chỉnh
          </button>

          <button
            className="btn btn-danger"
            style={{ justifyContent: "center" }}
            onClick={() => onTeacherDecision("REJECTED", null, "Giáo viên nhận thấy lớp chưa sẵn sàng.")}
            disabled={isWaitingForFirstRec || isInferring}
          >
            <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 18L18 6M6 6l12 12" />
            </svg>
            Từ Chối
          </button>
        </div>
      </div>
    </div>
  );
}
