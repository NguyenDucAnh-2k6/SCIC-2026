import { useEffect, useRef, useState } from 'react';
import './LearnerApp.css';
import { createClassTwinTracker } from './classtwin-tracker';

const CLASS_ID = 'class_scic_01';
const MICRO_VIDEO_SECONDS = 134;

function formatClock(totalSeconds) {
  const sec = Math.max(0, Math.floor(totalSeconds));
  const mins = String(Math.floor(sec / 60)).padStart(2, '0');
  const rem = String(sec % 60).padStart(2, '0');
  return `${mins}:${rem}`;
}

export default function LearnerApp() {
  const [learners, setLearners] = useState([]);
  const [assignment, setAssignment] = useState(null);
  const [studentId, setStudentId] = useState('');
  const [questionIndex, setQuestionIndex] = useState(0);
  const [choice, setChoice] = useState(null);
  const [hints, setHints] = useState(0);
  const [attempts, setAttempts] = useState(0);
  const [stepFeedbackMap, setStepFeedbackMap] = useState({});
  const [result, setResult] = useState(null);
  const [sessionHistory, setSessionHistory] = useState([]);
  const [isCompleted, setIsCompleted] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [isVideoPlaying, setIsVideoPlaying] = useState(false);
  const [videoTimeSec, setVideoTimeSec] = useState(0);
  const [liveTelemetry, setLiveTelemetry] = useState({
    focusRatio: 1.0,
    cursorJitter: 1.0,
    videoProgress: 0,
    attempts: 1,
    vleClicks: 0,
    probConcentrating: 0.65,
    probConfused: 0.12,
    probFrustrated: 0.08,
    probBored: 0.15,
  });

  const trackerRef = useRef(null);
  if (trackerRef.current === null) {
    trackerRef.current = createClassTwinTracker();
  }
  const lastOpenedRef = useRef('');
  const pollTimersRef = useRef(new Set());
  const isMountedRef = useRef(true);
  const question = assignment?.questions?.[questionIndex];

  useEffect(() => {
    isMountedRef.current = true;
    const timers = pollTimersRef.current;
    return () => {
      isMountedRef.current = false;
      timers.forEach(t => clearTimeout(t));
      timers.clear();
    };
  }, []);

  const startInferencePoll = (eventId) => {
    if (!eventId) return;
    let attemptsCount = 0;

    const applyAnalysis = (analysis) => {
      if (!isMountedRef.current) return;
      setResult(current => (current?.event_id === eventId ? { ...current, ...analysis } : current));
      setSessionHistory(prev =>
        prev.map(item =>
          item.eventId === eventId
            ? {
                ...item,
                inferenceStatus: analysis.inference_status || item.inferenceStatus,
                masteryAfter: analysis.mastery ?? item.masteryAfter,
                probeMastery: analysis.probe_mastery ?? item.probeMastery,
                uncertainty: analysis.uncertainty ?? item.uncertainty,
                dktActive: analysis.dkt_active !== undefined ? Boolean(analysis.dkt_active) : item.dktActive,
                semanticActive: analysis.semantic_active !== undefined ? Boolean(analysis.semantic_active) : item.semanticActive,
                embedProvider: analysis.embed_provider ?? item.embedProvider,
                stateSnapshot: analysis.state_snapshot ?? item.stateSnapshot,
                inferenceLog: analysis.inference_log || item.inferenceLog,
              }
            : item
        )
      );
    };

    const schedule = (fn, delayMs) => {
      const id = setTimeout(() => {
        pollTimersRef.current.delete(id);
        fn();
      }, delayMs);
      pollTimersRef.current.add(id);
    };

    const pollOnce = async () => {
      if (!isMountedRef.current) return;
      attemptsCount += 1;
      try {
        const response = await fetch(`/v1/answers/${encodeURIComponent(eventId)}/inference`, { cache: 'no-store' });
        if (response.status === 404) {
          applyAnalysis({ inference_status: 'unavailable' });
          return;
        }
        if (response.ok) {
          const analysis = await response.json();
          if (analysis.inference_status && analysis.inference_status !== 'pending') {
            applyAnalysis(analysis);
            return;
          }
        }
      } catch {
        // Retry briefly on transient network hiccup
      }
      if (attemptsCount >= 40) {
        applyAnalysis({ inference_status: 'unavailable' });
        return;
      }
      schedule(pollOnce, 300);
    };

    schedule(pollOnce, 120);
  };

  useEffect(() => {
    let cancelled = false;
    const loadLearners = async () => {
      try {
        let response = await fetch(`/v1/classes/${CLASS_ID}/students`);
        let data = response.ok ? await response.json() : { students: [] };
        if (!data.students?.length) {
          await fetch('/v1/demo/init-classroom', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ class_id: CLASS_ID, cohort_size: 48, seed: 42, duration_minutes: 180 })
          });
          response = await fetch(`/v1/classes/${CLASS_ID}/students`);
          data = response.ok ? await response.json() : { students: [] };
        }
        if (!cancelled) {
          const cohort = data.students || [];
          setLearners(cohort);
          const params = new URLSearchParams(window.location.search);
          const requestedId = params.get('student');
          const savedId = window.sessionStorage.getItem('classtwin_learner_slot');
          const validIds = new Set(cohort.map(item => item.id));
          let assignedId = '';
          if (requestedId && validIds.has(requestedId)) {
            assignedId = requestedId;
          } else if (savedId && validIds.has(savedId)) {
            assignedId = savedId;
          } else {
            try {
              const claimRes = await fetch(`/v1/classes/${CLASS_ID}/claim-slot`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({}),
              });
              if (claimRes.ok) {
                const claimed = await claimRes.json();
                if (claimed?.student_id && validIds.has(claimed.student_id)) {
                  assignedId = claimed.student_id;
                }
              }
            } catch {
              // Fallback below if claim endpoint is unreachable
            }
            if (!assignedId) {
              const firstFree = cohort.find(item => !item.in_use);
              assignedId = firstFree?.id || cohort[0]?.id || 'demo_learner_01';
            }
          }
          window.sessionStorage.setItem('classtwin_learner_slot', assignedId);
          setStudentId(assignedId);
          const assignmentResponse = await fetch(`/v1/classes/${CLASS_ID}/assignments/active`);
          if (assignmentResponse.ok) setAssignment(await assignmentResponse.json());
          else setError('Lớp chưa được giáo viên giao bài. Hãy mở trang giáo viên để tạo và giao bài.');
        }
      } catch {
        if (!cancelled) setError('Không kết nối được backend. Hãy chạy ClassTwin API rồi tải lại trang.');
      }
    };
    loadLearners();
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    const tracker = trackerRef.current;
    const onMouseMove = (event) => tracker.recordMouseSample(event.clientX, event.clientY);
    const onVisibilityChange = () => tracker.recordFocusState(document.hidden);
    const onBlur = () => tracker.recordFocusState(true);
    const onFocus = () => tracker.recordFocusState(false);

    window.addEventListener('mousemove', onMouseMove);
    document.addEventListener('visibilitychange', onVisibilityChange);
    window.addEventListener('blur', onBlur);
    window.addEventListener('focus', onFocus);

    const previewTimer = setInterval(() => {
      const snap = tracker.getTelemetrySnapshot();
      setLiveTelemetry(snap.livePreview);
    }, 600);

    return () => {
      window.removeEventListener('mousemove', onMouseMove);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      window.removeEventListener('blur', onBlur);
      window.removeEventListener('focus', onFocus);
      clearInterval(previewTimer);
    };
  }, []);

  useEffect(() => {
    if (!isVideoPlaying) return undefined;
    const timer = setInterval(() => {
      setVideoTimeSec((prev) => {
        const next = prev + 1 >= MICRO_VIDEO_SECONDS ? MICRO_VIDEO_SECONDS : prev + 1;
        trackerRef.current.updateVideoProgress(next, MICRO_VIDEO_SECONDS);
        if (next >= MICRO_VIDEO_SECONDS) {
          setIsVideoPlaying(false);
        }
        return next;
      });
    }, 1000);
    return () => clearInterval(timer);
  }, [isVideoPlaying]);

  useEffect(() => {
    if (!assignment || !question || !studentId) return;
    const openKey = `${assignment.id}:${question.id}:${studentId}`;
    if (lastOpenedRef.current === openKey) return;
    lastOpenedRef.current = openKey;
    trackerRef.current.resetQuestion();
    fetch('/v1/events:batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ events: [{
        event_type: 'question_open', class_id: CLASS_ID, assignment_id: assignment.id,
        student_id: studentId, question_id: question.id, event_ts_ms: Date.now(),
        source: 'classtwin_lms'
      }] })
    }).catch(reason => console.warn('Could not record opened question:', reason));
  }, [assignment, question, studentId]);

  const emitLiveEvent = (eventType, extra = {}) => {
    if (!assignment || !question || !studentId) return;
    const snap = trackerRef.current.getTelemetrySnapshot();
    fetch('/v1/events:batch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        events: [{
          event_type: eventType,
          class_id: CLASS_ID,
          assignment_id: assignment.id,
          student_id: studentId,
          question_id: question.id,
          event_ts_ms: Date.now(),
          source: 'classtwin_lms',
          hints_used: snap.hints_used,
          attempts: snap.attempts,
          vle_clicks: snap.vle_clicks,
          completed_questions: snap.completed_questions,
          total_questions: assignment?.questions?.length || 0,
          video_progress: snap.video_progress,
          focus_ratio: snap.focus_ratio,
          cursor_jitter: snap.cursor_jitter,
          dwell_ms: snap.dwell_ms,
          session_fatigue_estimate: snap.session_fatigue_estimate,
          prob_frustrated: snap.prob_frustrated,
          prob_confused: snap.prob_confused,
          prob_concentrating: snap.prob_concentrating,
          prob_bored: snap.prob_bored,
          step_error_rate: snap.step_error_rate,
          step_feedback: snap.step_feedback,
          ...extra,
        }]
      })
    }).catch(reason => console.warn('Could not stream live event:', reason));
  };

  const handleOptionSelect = (index) => {
    trackerRef.current.recordOptionClick(index);
    const snap = trackerRef.current.getTelemetrySnapshot();
    setAttempts(snap.attempts);
    setLiveTelemetry(snap.livePreview);
    setChoice(index);
  };

  const handleHintClick = () => {
    trackerRef.current.recordHint();
    setHints((count) => count + 1);
    const snap = trackerRef.current.getTelemetrySnapshot();
    setLiveTelemetry(snap.livePreview);
  };

  const handleStepFeedback = (understood) => {
    const stepIndex = Math.max(0, hints - 1);
    setStepFeedbackMap(prev => ({ ...prev, [stepIndex]: understood }));
    trackerRef.current.recordStepOutcome(stepIndex, understood);
    const snap = trackerRef.current.getTelemetrySnapshot();
    setLiveTelemetry(snap.livePreview);
    emitLiveEvent('step_feedback', { step_index: stepIndex, step_understood: understood });
  };

  const handleSeekVideo = (event) => {
    const nextSec = Number(event.target.value);
    setVideoTimeSec(nextSec);
    trackerRef.current.updateVideoProgress(nextSec, MICRO_VIDEO_SECONDS, true);
    const snap = trackerRef.current.getTelemetrySnapshot();
    setLiveTelemetry(snap.livePreview);
  };

  const submitAnswer = async () => {
    if (choice === null || busy || result) return;
    setBusy(true);
    setError('');
    trackerRef.current.recordSubmission(question.id);
    const snap = trackerRef.current.getTelemetrySnapshot();
    setLiveTelemetry(snap.livePreview);
    try {
      const payload = {
        assignment_id: assignment.id,
        class_id: CLASS_ID,
        student_id: studentId,
        question_id: question.id,
        selected_index: choice,
        response_ms: snap.response_ms,
        first_click_ms: snap.first_click_ms,
        hints_used: snap.hints_used,
        attempts: snap.attempts,
        vle_clicks: snap.vle_clicks,
        completed_questions: snap.completed_questions,
        total_questions: assignment?.questions?.length || 0,
        video_progress: snap.video_progress,
        focus_ratio: snap.focus_ratio,
        cursor_jitter: snap.cursor_jitter,
        dwell_ms: snap.dwell_ms,
        session_fatigue_estimate: snap.session_fatigue_estimate,
        prob_frustrated: snap.prob_frustrated,
        prob_confused: snap.prob_confused,
        prob_concentrating: snap.prob_concentrating,
        prob_bored: snap.prob_bored,
        step_error_rate: snap.step_error_rate,
        step_feedback: snap.step_feedback,
      };
      const response = await fetch(`/v1/assignments/${encodeURIComponent(assignment.id)}/answers`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!response.ok) {
        let serverDetail = '';
        try {
          const errBody = await response.json();
          serverDetail = typeof errBody?.detail === 'string'
            ? errBody.detail
            : errBody?.detail
              ? JSON.stringify(errBody.detail)
              : '';
        } catch {
          serverDetail = '';
        }
        if (response.status === 404) {
          const refreshRes = await fetch(`/v1/classes/${CLASS_ID}/assignments/active`);
          if (refreshRes.ok) {
            setAssignment(await refreshRes.json());
            setQuestionIndex(0);
            setChoice(null);
            setHints(0);
            setAttempts(0);
            setStepFeedbackMap({});
            throw new Error('Bài tập vừa được cập nhật hoặc máy chủ vừa khởi động lại. Hệ thống đã tải lại đề mới, hãy chọn đáp án và nộp lại.');
          }
        }
        throw new Error(serverDetail || `API trả về mã lỗi ${response.status}.`);
      }
      const resData = await response.json();
      setResult(resData);
      setSessionHistory(prev => {
        const entry = {
          eventId: resData.event_id || null,
          inferenceStatus: resData.inference_status || (resData.state_snapshot ? 'completed' : 'pending'),
          questionId: question.id,
          prompt: question.prompt,
          topic: question.topic,
          skills: question.skills || [],
          isCorrect: Boolean(resData.is_correct),
          responseMs: snap.response_ms,
          hintsUsed: snap.hints_used,
          attempts: snap.attempts,
          masteryAfter: resData.mastery ?? null,
          probeMastery: resData.probe_mastery ?? null,
          uncertainty: resData.uncertainty ?? null,
          dktActive: Boolean(resData.dkt_active),
          semanticActive: Boolean(resData.semantic_active),
          embedProvider: resData.embed_provider ?? null,
          stateSnapshot: resData.state_snapshot ?? null,
          inferenceLog: resData.inference_log || [],
        };
        const existingIdx = prev.findIndex(item => item.questionId === question.id);
        if (existingIdx >= 0) {
          return prev.map((item, i) => (i === existingIdx ? entry : item));
        }
        return [...prev, entry];
      });
      if (resData.inference_status === 'pending' && resData.event_id) {
        startInferencePoll(resData.event_id);
      }
    } catch (submitError) {
      setError(submitError.message || 'Không gửi được câu trả lời lên máy chủ.');
    } finally {
      setBusy(false);
    }
  };

  const resetQuestionInputs = () => {
    setChoice(null);
    setHints(0);
    setAttempts(0);
    setStepFeedbackMap({});
    setResult(null);
    trackerRef.current.resetQuestion();
  };

  const nextQuestion = () => {
    const totalQ = assignment?.questions?.length || 1;
    if (questionIndex + 1 >= totalQ) {
      setIsCompleted(true);
      resetQuestionInputs();
      return;
    }
    setQuestionIndex(index => index + 1);
    resetQuestionInputs();
  };

  const restartAssignment = async () => {
    setError('');
    try {
      const assignmentResponse = await fetch(`/v1/classes/${CLASS_ID}/assignments/active`);
      if (assignmentResponse.ok) {
        setAssignment(await assignmentResponse.json());
      }
    } catch {
      // Keep current assignment if offline refresh fails
    }
    setQuestionIndex(0);
    setSessionHistory([]);
    setIsCompleted(false);
    resetQuestionInputs();
  };

  const availableHints = question?.hints || [];
  const revealedHints = availableHints.slice(0, hints);
  const activeStepIndex = Math.max(0, hints - 1);
  const currentStepChecked = stepFeedbackMap[activeStepIndex] ?? null;
  const lastHistory = sessionHistory[sessionHistory.length - 1] || null;
  const activeSnapshot = result?.state_snapshot || lastHistory?.stateSnapshot || null;
  const nonPriorCount = activeSnapshot
    ? Object.values(activeSnapshot.provenance).filter(source => source !== 'prior').length
    : 0;
  const totalQuestionsCount = assignment?.questions?.length || 0;
  const isLastQuestion = totalQuestionsCount > 0 && questionIndex + 1 >= totalQuestionsCount;
  const correctCount = sessionHistory.filter(item => item.isCorrect).length;
  const accuracyPct = sessionHistory.length ? Math.round((correctCount / sessionHistory.length) * 100) : 0;
  const avgResponseSec = sessionHistory.length
    ? (sessionHistory.reduce((acc, item) => acc + (item.responseMs || 0), 0) / sessionHistory.length / 1000).toFixed(1)
    : '0.0';
  const totalHintsUsed = sessionHistory.reduce((acc, item) => acc + (item.hintsUsed || 0), 0);
  const latestMastery = result?.mastery ?? lastHistory?.masteryAfter ?? null;

  return (
    <div className="learner-page">
      <header className="learner-header">
        <a className="learner-brand" href="/learn"><span>CT</span><div>ClassTwin <small>LEARNING SPACE</small></div></a>
        <nav><a href="/teacher">Trang giáo viên ↗</a><a href="/">Digital Twin</a></nav>
      </header>
      <main className="learner-layout">
        <section className="learner-welcome">
          <div className="learner-eyebrow">LỚP HỌC SỐ · TOÁN ỨNG DỤNG</div>
          <h1>Học theo nhịp độ<br /><em>của bạn.</em></h1>
          <p>Hoàn thành video vi mô, các bước gợi ý và câu hỏi. ClassTwin ghi nhận telemetry phi camera để cập nhật GRU-DKT.</p>
          <label className="learner-select-label" htmlFor="learner-select">Học viên demo (tự gán slot trống)</label>
          <select
            id="learner-select"
            value={studentId}
            onChange={event => {
              const nextId = event.target.value;
              window.sessionStorage.setItem('classtwin_learner_slot', nextId);
              setStudentId(nextId);
              setQuestionIndex(0);
              setSessionHistory([]);
              setIsCompleted(false);
              resetQuestionInputs();
            }}
          >
            {learners.map((learner, index) => (
              <option value={learner.id} key={learner.id}>
                {learner.display_name || `Học viên ${String(index + 1).padStart(2, '0')}`}
                {learner.in_use && learner.id !== studentId ? ' (đang có người thử)' : ''}
              </option>
            ))}
            {!learners.length && <option value="demo_learner_01">Học viên demo</option>}
          </select>
          <div className={`learner-progress ${busy ? 'inferring-blur' : ''}`}>
            <div><span>{assignment?.title || 'BÀI TẬP'}</span><strong>{busy ? 'ĐANG CHẤM…' : isCompleted ? 'HOÀN THÀNH' : result ? 'ĐÃ NỘP' : 'ĐANG HỌC'}</strong></div>
            <div className="progress-track"><i style={{ width: isCompleted ? '100%' : result ? `${Math.round(((questionIndex + 1) / (totalQuestionsCount || 1)) * 100)}%` : `${Math.max(12, Math.round((questionIndex / (totalQuestionsCount || 1)) * 100))}%` }} /></div>
            <small>
              {isCompleted
                ? `Đã xong ${sessionHistory.length}/${totalQuestionsCount || sessionHistory.length} câu · Đúng ${correctCount} (${accuracyPct}%)`
                : `Bài ${questionIndex + 1} / ${totalQuestionsCount || '—'} · lần chọn: ${Math.max(1, attempts)}`}
              {latestMastery !== null && latestMastery !== undefined ? ` · DKT Mastery: ${(latestMastery * 100).toFixed(1)}%` : ''}
            </small>
          </div>
          <div className="learner-note">
            <span>✦</span>
            <p>
              <b>Tracker UC1–UC4 &amp; OULAD đang hoạt động (phi camera)</b><br />
              Focus: {Math.round(liveTelemetry.focusRatio * 100)}% · Jitter: {liveTelemetry.cursorJitter.toFixed(2)} · Tập trung: {Math.round(liveTelemetry.probConcentrating * 100)}% · Video: {Math.round(liveTelemetry.videoProgress * 100)}% · VLE: {liveTelemetry.vleClicks}
            </p>
          </div>
        </section>

        <section className="lesson-card">
          <div className="lesson-topline"><span>CHƯƠNG 01 <b>—</b> {question?.topic?.toUpperCase() || 'BÀI HỌC'}</span><span>{String(questionIndex + 1).padStart(2, '0')} / {String(assignment?.questions?.length || 0).padStart(2, '0')}</span></div>
          <div className={`lesson-video ${isVideoPlaying ? 'playing' : ''}`}>
            <div className="video-orbit orbit-one"/>
            <div className="video-orbit orbit-two"/>
            <button
              type="button"
              className="video-play"
              aria-label={isVideoPlaying ? 'Tạm dừng video bài giảng' : 'Phát video bài giảng vi mô'}
              onClick={() => {
                trackerRef.current.recordFirstInteraction();
                trackerRef.current.updateVideoProgress(videoTimeSec || 1, MICRO_VIDEO_SECONDS, true);
                const nextPlaying = !isVideoPlaying;
                setIsVideoPlaying(nextPlaying);
                if (nextPlaying) {
                  emitLiveEvent('video_interact');
                }
              }}
            >
              {isVideoPlaying ? '❚❚' : '▶'}
            </button>
            <span>MICRO LESSON · {formatClock(videoTimeSec)} / {formatClock(MICRO_VIDEO_SECONDS)}</span>
            <div className="video-caption">Một phương trình,<br />một bước giải.</div>
            <div className="video-controls">
              <input
                type="range"
                min={0}
                max={MICRO_VIDEO_SECONDS}
                value={videoTimeSec}
                onChange={handleSeekVideo}
                aria-label="Tiến độ xem video vi mô"
              />
            </div>
          </div>
          <div className="lesson-content">
            {isCompleted ? (
              <div className="completion-dashboard reveal-value">
                <div className="lesson-heading">
                  <div>
                    <small>{assignment?.title?.toUpperCase() || 'TỔNG KẾT BÀI LÀM'}</small>
                    <h2>Tổng kết kết quả học tập</h2>
                  </div>
                  <span className="lesson-tag">✓ Hoàn thành {sessionHistory.length}/{totalQuestionsCount || sessionHistory.length}</span>
                </div>

                <div className="summary-kpi-grid">
                  <div className="summary-kpi-card accent">
                    <span>Số câu đúng</span>
                    <strong>{correctCount}/{sessionHistory.length}</strong>
                    <small>Tỷ lệ chính xác {accuracyPct}%</small>
                  </div>
                  <div className="summary-kpi-card">
                    <span>DKT Mastery ước lượng</span>
                    <strong>{latestMastery !== null ? `${(latestMastery * 100).toFixed(1)}%` : (lastHistory?.inferenceStatus === 'pending' ? 'Đang tính…' : '—')}</strong>
                    <small>{lastHistory?.semanticActive ? `Semantic-GRU (${lastHistory.embedProvider || '384D'})` : (lastHistory?.dktActive ? 'GRU-DKT (128D)' : (lastHistory?.inferenceStatus === 'pending' ? 'Đang đồng bộ DKT…' : 'Heuristic'))}</small>
                  </div>
                  <div className="summary-kpi-card">
                    <span>Phản hồi &amp; Gợi ý</span>
                    <strong>{avgResponseSec}s</strong>
                    <small>TB mỗi câu · {totalHintsUsed} lần xem gợi ý</small>
                  </div>
                  <div className="summary-kpi-card">
                    <span>Vector trạng thái số</span>
                    <strong>{nonPriorCount}/32</strong>
                    <small>Chiều thực tế từ dữ liệu học tập</small>
                  </div>
                </div>

                <div className="summary-section">
                  <div className="summary-section-title">Chi tiết từng câu đã trả lời</div>
                  <div className="summary-question-list">
                    {sessionHistory.map((item, idx) => (
                      <div className={`summary-question-row ${item.isCorrect ? 'ok' : 'bad'}`} key={item.questionId}>
                        <span className="summary-q-badge">{item.isCorrect ? '✓' : '×'}</span>
                        <div>
                          <b>Câu {idx + 1}: {item.prompt}</b>
                          <small>{item.topic}{item.skills?.length ? ` · ${item.skills[0]}` : ''} · {(item.responseMs / 1000).toFixed(1)}s · {item.attempts} lần chọn</small>
                        </div>
                        <strong>{item.masteryAfter !== null && item.masteryAfter !== undefined ? `${(item.masteryAfter * 100).toFixed(0)}%` : '—'}</strong>
                      </div>
                    ))}
                  </div>
                </div>

                {activeSnapshot && (
                  <div className="summary-section">
                    <div className="summary-section-title">
                      Vector đặc trưng {activeSnapshot.dimension} chiều đã gửi lên Digital Twin ({nonPriorCount} chiều thực tế / suy ra)
                    </div>
                    <div className="state-snapshot-list summary-vector-grid">
                      {activeSnapshot.feature_names.map((name, index) => (
                        <div key={name}>
                          <span>{name}</span>
                          <strong>{Number(activeSnapshot.values[index]).toFixed(3)}</strong>
                          <small>{activeSnapshot.provenance[name] === 'prior' ? 'prior' : activeSnapshot.provenance[name] === 'derived' ? 'suy ra' : activeSnapshot.provenance[name] === 'simulated' ? 'mô phỏng' : 'quan sát'}</small>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="summary-actions">
                  <button type="button" className="hint-button" onClick={restartAssignment}>
                    Làm lại / Nhận đề mới ↺
                  </button>
                  <a className="submit-answer summary-twin-link" href="/">
                    Xem lớp trên Digital Twin <span>→</span>
                  </a>
                </div>
              </div>
            ) : (
              <>
                {question ? <>
                  <div className="lesson-heading"><div><small>{assignment.title.toUpperCase()}</small><h2>Câu {questionIndex + 1}</h2></div><span className="lesson-tag">● Đang học</span></div>
                  <p className="question-prompt">{question.prompt}</p>
                  {question.image_url && (
                    <div className="question-figure">
                      <img src={question.image_url} alt="Hình minh họa cho câu hỏi" />
                    </div>
                  )}
                  {revealedHints.length > 0 && (
                    <div className="step-hints-box">
                      <div className="step-hints-title">Giàn giáo từng bước (UC4 · Bridge to Algebra)</div>
                      {revealedHints.map((hintText, idx) => (
                        <div className="step-hint-item" key={idx}>• {hintText}</div>
                      ))}
                      <div className="step-check-row">
                        <span>Bước {activeStepIndex + 1} này có giúp bạn giải tiếp?</span>
                        <div>
                          <button type="button" className={currentStepChecked === true ? 'active' : ''} onClick={() => handleStepFeedback(true)}>Đã hiểu</button>
                          <button type="button" className={currentStepChecked === false ? 'active warn' : ''} onClick={() => handleStepFeedback(false)}>Còn vướng</button>
                        </div>
                      </div>
                    </div>
                  )}
                  <div className="answer-list">
                    {question.options.map((answer, index) => {
                      const isCorrectChoice = result?.is_correct && choice === index;
                      const isWrongChoice = result && choice === index && !result.is_correct;
                      return <button key={answer} disabled={Boolean(result) || busy} className={`answer-option ${choice === index ? 'selected' : ''} ${isCorrectChoice ? 'correct' : ''} ${isWrongChoice ? 'incorrect' : ''}`} onClick={() => handleOptionSelect(index)}><span>{String.fromCharCode(65 + index)}</span>{answer}<i>{isCorrectChoice ? '✓' : isWrongChoice ? '×' : ''}</i></button>;
                    })}
                  </div>
                </> : <div className="assignment-empty">{error || 'Đang tải bài được giao…'}</div>}

                {busy && (
                  <div className="learner-inferring-log">
                    <span className="infer-dot" />
                    <div>
                      <strong>Đang kiểm tra đáp án…</strong>
                    </div>
                  </div>
                )}

                {result && <div className={`answer-feedback ${result.is_correct ? 'positive' : 'try-again'} reveal-value`}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                    <b>{result.is_correct ? 'Chính xác!' : 'Mình cùng xem lại nhé.'}</b>
                    {(result.inference_status === 'completed' || result.dkt_active || result.semantic_active) && <span style={{
                      fontSize: '0.72rem',
                      fontWeight: 700,
                      padding: '3px 9px',
                      borderRadius: '999px',
                      background: result.semantic_active ? '#ecfdf5' : '#eff6ff',
                      color: result.semantic_active ? '#047857' : '#1d4ed8',
                      border: `1px solid ${result.semantic_active ? '#a7f3d0' : '#bfdbfe'}`
                    }}>
                      {result.semantic_active
                        ? `Semantic-GRU-DKT · ${result.embed_provider || '384D'}`
                        : (result.dkt_active ? 'GRU-DKT (128D)' : 'Heuristic Fallback')}
                    </span>}
                  </div>
                  <span>{result.explanation}</span>
                  {result.inference_log && (
                    <div className="inference-trace-box">
                      {result.inference_log.map((line, idx) => <div key={idx}>▸ {line}</div>)}
                    </div>
                  )}
                  {result.state_snapshot && <details className="state-snapshot">
                    <summary>Vector trạng thái: {result.state_snapshot.dimension} chiều · {nonPriorCount} chiều từ dữ liệu hoặc suy ra ({result.semantic_active ? `Semantic-GRU Active · ${result.embed_provider || '384D'}` : (result.dkt_active ? 'GRU-DKT Active' : 'Heuristic')})</summary>
                    <div className="state-snapshot-list">
                      {result.state_snapshot.feature_names.map((name, index) => <div key={name}>
                        <span>{name}</span><strong>{Number(result.state_snapshot.values[index]).toFixed(3)}</strong>
                        <small>{result.state_snapshot.provenance[name] === 'prior' ? 'prior' : result.state_snapshot.provenance[name] === 'derived' ? 'suy ra' : result.state_snapshot.provenance[name] === 'simulated' ? 'mô phỏng' : 'quan sát'}</small>
                      </div>)}
                    </div>
                  </details>}
                </div>}
                {error && <div className="learner-error">{error}</div>}
                <div className="lesson-actions">
                  <button className="hint-button" onClick={handleHintClick} disabled={Boolean(result) || !question || (availableHints.length > 0 && hints >= availableHints.length)}>Gợi ý bước ({hints}{availableHints.length ? `/${availableHints.length}` : ''})</button>
                  {!result ? <button className="submit-answer" onClick={submitAnswer} disabled={choice === null || busy || !question}>{busy ? 'Đang chấm…' : 'Kiểm tra đáp án'} <span>→</span></button> : <button className="submit-answer" onClick={nextQuestion}>{isLastQuestion ? 'Hoàn thành & xem tổng kết' : 'Bài tiếp theo'} <span>→</span></button>}
                </div>
              </>
            )}
          </div>
        </section>
      </main>
      <footer className="learner-footer"><span>CLASSTWIN <b>·</b> DIGITAL TWIN FOR LEARNING</span><span>Dữ liệu demo · không dùng thông tin cá nhân thật</span></footer>
    </div>
  );
}
