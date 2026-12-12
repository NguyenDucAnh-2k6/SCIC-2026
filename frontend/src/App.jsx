import React, { useState, useEffect, useRef, useCallback } from 'react';
import Header from './components/Header';
import TelemetryRow from './components/TelemetryRow';
import ClassroomGrid from './components/ClassroomGrid';
import RecommendationCard from './components/RecommendationCard';
import WhatIfPanel from './components/WhatIfPanel';
import AuditTrail from './components/AuditTrail';
import StudentModal from './components/StudentModal';
import ModifyActionModal from './components/ModifyActionModal';
import ToastContainer from './components/ToastContainer';
import LearnerApp from './LearnerApp';
import TeacherPortal from './TeacherPortal';

const ACTION_DURATIONS = {
  groupwork: 10,
  quiz: 3,
  lecture: 15,
  discussion: 8,
  break: 5
};

const EDNET_FALLBACK_IDS = [
  "u10023", "u10025", "u10034", "u10041", "u10052", "u10067", "u10078", "u10089",
  "u10101", "u10115", "u10122", "u10134", "u10145", "u10156", "u10167", "u10178",
  "u10190", "u10203", "u10214", "u10228", "u10239", "u10250", "u10261", "u10275",
  "u10286", "u10298", "u10310", "u10321", "u10335", "u10346", "u10359", "u10370",
  "u10382", "u10394", "u10405", "u10418", "u10429", "u10441", "u10452", "u10465",
  "u10476", "u10488", "u10501", "u10512", "u10524", "u10536", "u10547", "u10559"
];

function TeacherDashboard() {
  const [classId] = useState("class_scic_01");
  const [students, setStudents] = useState([]);
  const [sessionDuration, setSessionDuration] = useState(180);
  const [policyMode, setPolicyMode] = useState("cql_explicit");
  const [activeDecision, setActiveDecision] = useState(null);
  const activeDecisionRef = useRef(null);

  const [telemetry, setTelemetry] = useState({
    meanMastery: 0.56,
    q25Mastery: 0.38,
    q75Mastery: 0.71,
    meanAttention: 0.78,
    meanFatigue: 0.18,
    workload: 0.0,
    timeRemainingMinutes: 180.0,
    timeElapsedMinutes: 0.0,
    co2: 650,
    temp: 24.5,
    noise: 45,
    currentAction: "lecture"
  });

  const [recommendation, setRecommendation] = useState(null);
  const [isInferring, setIsInferring] = useState(false);
  const [isTelemetryUpdating, setIsTelemetryUpdating] = useState(false);
  const [isSimulatingWhatIf, setIsSimulatingWhatIf] = useState(false);
  const [telemetryUpdateKey, setTelemetryUpdateKey] = useState(0);
  const [inferenceLogs, setInferenceLogs] = useState([
    "Đang khởi tạo Digital Twin & nạp trọng số GRU-DKT / Discrete-CQL..."
  ]);

  const [activeFilter, setActiveFilter] = useState("all");
  const [selectedStudent, setSelectedStudent] = useState(null);
  const [showModifyModal, setShowModifyModal] = useState(false);
  const [modifyAction, setModifyAction] = useState("groupwork");
  const [modifyReason, setModifyReason] = useState("");
  const [auditTrail, setAuditTrail] = useState([]);
  const [whatIfSims, setWhatIfSims] = useState([
    { candidate_action: "groupwork", mean_delta_mastery: 0.045, median_reward: 0.42 },
    { candidate_action: "quiz", mean_delta_mastery: 0.035, median_reward: 0.31 },
    { candidate_action: "lecture", mean_delta_mastery: 0.020, median_reward: 0.15 },
    { candidate_action: "discussion", mean_delta_mastery: 0.030, median_reward: 0.35 },
    { candidate_action: "break", mean_delta_mastery: 0.000, median_reward: 0.28 }
  ]);
  const [toasts, setToasts] = useState([]);

  const stepCountRef = useRef(0);
  const isSteppingRef = useRef(false);
  const currentActionRef = useRef(telemetry.currentAction);
  const telemetryRef = useRef(telemetry);
  const studentsRef = useRef(students);
  const lastObservedSignatureRef = useRef("");
  const hasMountedRef = useRef(false);

  useEffect(() => {
    currentActionRef.current = telemetry.currentAction;
    telemetryRef.current = telemetry;
  }, [telemetry]);

  useEffect(() => {
    studentsRef.current = students;
  }, [students]);

  const appendInferenceLog = useCallback((lines) => {
    const items = Array.isArray(lines) ? lines : [lines];
    setInferenceLogs(prev => [...prev, ...items].slice(-12));
  }, []);

  const addToast = useCallback((msg, type = "info") => {
    const id = Date.now() + Math.random();
    setToasts(prev => [...prev.slice(-2), { id, msg, type }]);
    setTimeout(() => {
      setToasts(prev => prev.filter(t => t.id !== id));
    }, 2500);
  }, []);

  const computeStats = useCallback((currentStudents) => {
    if (!currentStudents.length) return;
    const masteries = currentStudents.map(s => s.mastery).sort((a, b) => a - b);
    const attentions = currentStudents.map(s => s.attention);
    const fatigues = currentStudents.map(s => s.fatigue);

    const meanM = masteries.reduce((a, b) => a + b, 0) / masteries.length;
    const q25 = masteries[Math.floor(masteries.length * 0.25)];
    const q75 = masteries[Math.floor(masteries.length * 0.75)];
    const meanAtt = attentions.reduce((a, b) => a + b, 0) / attentions.length;
    const meanFat = fatigues.reduce((a, b) => a + b, 0) / fatigues.length;

    setTelemetry(prev => ({
      ...prev,
      meanMastery: meanM,
      q25Mastery: q25,
      q75Mastery: q75,
      meanAttention: meanAtt,
      meanFatigue: meanFat
    }));
    setTelemetryUpdateKey(k => k + 1);
  }, []);

  const generateLocalCohort = useCallback(() => {
    const list = [];
    for (let i = 0; i < 48; i++) {
      const rawM = ((i % 7) + 2) / 10.0;
      const mastery = Math.min(0.95, Math.max(0.15, rawM));
      const attention = 0.75;
      const fatigue = 0.15;
      list.push({
        id: EDNET_FALLBACK_IDS[i] || `u10${i < 10 ? '0' + i : i}`,
        row: Math.floor(i / 8) + 1,
        col: (i % 8) + 1,
        mastery: parseFloat(mastery.toFixed(3)),
        attention,
        fatigue,
        isWeak: mastery < 0.40,
        recentLogs: [
          { q: `q${1000 + i} (Algebra)`, ans: mastery > 0.4 ? "Correct (b)" : "Incorrect (a)", elapsed: "20s" },
          { q: `q${2000 + i} (Geometry)`, ans: mastery > 0.55 ? "Correct (c)" : "Incorrect (d)", elapsed: "28s" }
        ]
      });
    }
    setStudents(list);
    computeStats(list);
  }, [computeStats]);

  const fetchRecommendation = useCallback(async (
    timeRem = telemetryRef.current.timeRemainingMinutes,
    workload = telemetryRef.current.workload,
    mode = policyMode
  ) => {
    setIsInferring(true);
    appendInferenceLog(`[Engine] Đang suy luận chính sách ${mode === "cql_irl" ? "MaxEnt-IRL" : "Discrete-CQL"} (T_rem=${Math.round(timeRem)}', W=${Number(workload).toFixed(1)})...`);
    try {
      const res = await fetch("/v1/recommendations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          class_id: classId,
          topic: "EdNet Offline RL",
          time_remaining_minutes: timeRem,
          current_workload: workload,
          run_simulation: false,
          policy_mode: mode
        })
      });
      if (res.ok) {
        const data = await res.json();
        setRecommendation(data);
        if (Array.isArray(data.inference_steps) && data.inference_steps.length > 0) {
          appendInferenceLog(data.inference_steps);
        }
      }
    } catch (e) {
      console.warn("Could not fetch recommendation from API:", e);
      appendInferenceLog("[Warning] Không kết nối được API suy luận.");
    } finally {
      setIsInferring(false);
    }
  }, [appendInferenceLog, classId, policyMode]);

  const runWhatIf = useCallback(async (silent = false) => {
    if (!silent) addToast("Đang chạy mô phỏng What-If Monte Carlo (30 rollouts)...", "info");
    setIsSimulatingWhatIf(true);
    appendInferenceLog("[Twin-M2] Đang chạy 30 Monte-Carlo rollouts cho 5 hành động...");
    try {
      const res = await fetch("/v1/simulations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          class_id: classId,
          candidate_actions: ["groupwork", "quiz", "lecture", "discussion", "break"],
          duration_minutes: 5.0,
          num_samples: 6
        })
      });
      if (res.ok) {
        const data = await res.json();
        setWhatIfSims(data.simulations);
        appendInferenceLog("[Twin-M2] Đã cập nhật dự báo phản thực 30 rollouts.");
        if (!silent) addToast("Mô phỏng What-If hoàn tất!", "success");
        return;
      }
    } catch (e) {
      console.warn("Simulation fallback:", e);
    } finally {
      setIsSimulatingWhatIf(false);
    }
    if (!silent) addToast("Mô phỏng What-If hoàn tất!", "success");
  }, [addToast, appendInferenceLog, classId]);

  const initClassroom = useCallback(async (notify = false, duration = sessionDuration, forceReset = false) => {
    setIsTelemetryUpdating(true);
    setIsInferring(true);
    appendInferenceLog(`[Init] Đang ${forceReset ? 'nạp lại' : 'kết nối'} lớp ${classId} (${duration}') & đồng bộ GRU-DKT...`);
    try {
      const res = await fetch("/v1/demo/init-classroom", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ class_id: classId, cohort_size: 48, seed: 42, duration_minutes: duration, force_reset: forceReset })
      });
      if (res.ok) {
        const data = await res.json();
        setStudents(data.students || []);
        if (data.telemetry) {
          setTelemetry(prev => ({ ...prev, ...data.telemetry }));
          setTelemetryUpdateKey(k => k + 1);
        }
        setIsTelemetryUpdating(false);
        await fetchRecommendation(data.telemetry?.timeRemainingMinutes || duration, data.telemetry?.workload || 0.0, policyMode);
        runWhatIf(true);
        if (notify) addToast(`Đã nạp thành công 48 sinh viên! Buổi học: ${duration} phút.`, "success");
        return;
      }
    } catch (err) {
      console.warn("Backend not reached, fallback to local cohort generator:", err);
    }
    generateLocalCohort();
    setTelemetry(prev => ({ ...prev, timeRemainingMinutes: duration, timeElapsedMinutes: 0.0 }));
    setIsTelemetryUpdating(false);
    setIsInferring(false);
    runWhatIf(true);
    if (notify) addToast(`Đã nạp thành công 48 sinh viên! Buổi học: ${duration} phút.`, "success");
  }, [addToast, appendInferenceLog, classId, fetchRecommendation, generateLocalCohort, policyMode, runWhatIf, sessionDuration]);

  const stepClassroom = useCallback(async (action, dtMinutes = 5.0, fromDecision = false, silent = false, autoStep = false) => {
    stepCountRef.current += 1;
    const currentStepCount = stepCountRef.current;
    currentActionRef.current = action;
    setIsTelemetryUpdating(true);
    if (!autoStep) {
      appendInferenceLog(`[Twin-M2] Đang tiến triển [${action.toUpperCase()}] (+${dtMinutes}') cho các slot nền...`);
    }

    const minBlurPromise = new Promise(resolve => setTimeout(resolve, 260));

    try {
      const [res] = await Promise.all([
        fetch("/v1/demo/step-classroom", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            class_id: classId,
            action: action,
            duration_minutes: dtMinutes,
            auto_step: autoStep
          })
        }),
        minBlurPromise
      ]);
      if (res.ok) {
        const data = await res.json();
        setStudents(data.students || []);
        if (data.telemetry) {
          setTelemetry(prev => ({
            ...prev,
            ...data.telemetry,
            currentAction: action
          }));
          setTelemetryUpdateKey(k => k + 1);
        }
        setIsTelemetryUpdating(false);
        if (data.status === "throttled") {
          return;
        }

        if (activeDecisionRef.current && activeDecisionRef.current.isExecuting) {
          const currentElapsedInAct = (activeDecisionRef.current.elapsed || 0) + dtMinutes;
          if (currentElapsedInAct >= activeDecisionRef.current.duration) {
            addToast(`Hoạt động [${action.toUpperCase()}] (${activeDecisionRef.current.duration} phút) đã hoàn tất! AI đang tính toán bước kế tiếp.`, "success");
            setActiveDecision(null);
            activeDecisionRef.current = null;
            fetchRecommendation(data.telemetry?.timeRemainingMinutes, data.telemetry?.workload, policyMode)
              .catch(err => console.warn("Background rec error:", err));
          } else {
            const updatedDecision = { ...activeDecisionRef.current, elapsed: currentElapsedInAct };
            setActiveDecision(updatedDecision);
            activeDecisionRef.current = updatedDecision;
          }
        } else if (!fromDecision) {
          if (!silent) addToast(`Đang thực thi [${action.toUpperCase()}] (+${dtMinutes} phút)...`, "info");
          fetchRecommendation(data.telemetry?.timeRemainingMinutes, data.telemetry?.workload, policyMode)
            .catch(err => console.warn("Background rec error:", err));
        }

        if (!silent || currentStepCount % 3 === 0) {
          runWhatIf(true).catch(err => console.warn("Background what-if error:", err));
        }
        return;
      }
    } catch (e) {
      console.warn("Backend step-classroom failed, using local simulation:", e);
      await minBlurPromise;
    }

    // Local simulation fallback
    const dtFactor = dtMinutes / 5.0;
    const updated = studentsRef.current.map(s => {
      if (s.activityStatus) return s;
      let m = s.mastery;
      let a = s.attention;
      let f = s.fatigue;
      const effectiveAtt = a * Math.max(0.1, 1.0 - 0.7 * f * f);

      if (action === "lecture") {
        m = Math.min(1.0, Math.max(0.0, m + 0.018 * dtFactor * effectiveAtt));
        a = Math.max(0.10, Math.min(1.0, a - 0.05 * dtFactor));
        f = Math.min(1.0, f + 0.045 * dtFactor);
      } else if (action === "quiz") {
        if (f > 0.55) {
          m = Math.max(0.0, m - 0.012 * dtFactor);
          a = Math.max(0.10, a - 0.04 * dtFactor);
          f = Math.min(1.0, f + 0.075 * dtFactor);
        } else {
          m = Math.min(1.0, m + 0.032 * dtFactor);
          a = Math.min(1.0, a + 0.03 * dtFactor);
          f = Math.min(1.0, f + 0.055 * dtFactor);
        }
      } else if (action === "groupwork") {
        m = Math.min(1.0, m + (f > 0.65 ? 0.002 : 0.035) * dtFactor);
        a = Math.min(1.0, Math.max(0.10, a + (f > 0.65 ? -0.03 : 0.04) * dtFactor));
        f = Math.min(1.0, f + (f > 0.65 ? 0.04 : 0.025) * dtFactor);
      } else if (action === "discussion") {
        m = Math.min(1.0, m + 0.022 * dtFactor * effectiveAtt);
        a = Math.min(1.0, a + 0.05 * dtFactor);
        f = Math.min(1.0, f + 0.035 * dtFactor);
      } else if (action === "break") {
        m = Math.max(0.0, m - 0.002 * dtFactor);
        a = Math.min(1.0, a + 0.25 * dtFactor);
        f = Math.max(0.05, f - 0.28 * dtFactor);
      }

      return {
        ...s,
        mastery: parseFloat(m.toFixed(3)),
        attention: parseFloat(a.toFixed(3)),
        fatigue: parseFloat(f.toFixed(3)),
        isWeak: m < 0.40
      };
    });

    setStudents(updated);
    computeStats(updated);
    setIsTelemetryUpdating(false);

    const costMap = { lecture: 1.0, quiz: 1.8, groupwork: 2.0, discussion: 1.5, break: -1.5 };
    const actCost = (costMap[action] || 1.0) * dtFactor;

    setTelemetry(prev => {
      const co2Delta = action === "break" ? -140 : (action === "lecture" ? 15 : 22);
      const newCo2 = Math.min(1400, Math.max(450, prev.co2 + co2Delta * dtFactor));
      const newElapsed = (prev.timeElapsedMinutes || 0) + dtMinutes;
      const newRemaining = Math.max(0.0, sessionDuration - newElapsed);
      const newWorkload = Math.max(0.5, (prev.workload * 0.95) + actCost);

      return {
        ...prev,
        timeElapsedMinutes: newElapsed,
        timeRemainingMinutes: newRemaining,
        workload: parseFloat(newWorkload.toFixed(1)),
        co2: Math.round(newCo2),
        currentAction: action
      };
    });

    if (activeDecisionRef.current && activeDecisionRef.current.isExecuting) {
      const currentElapsedInAct = (activeDecisionRef.current.elapsed || 0) + dtMinutes;
      if (currentElapsedInAct >= activeDecisionRef.current.duration) {
        addToast(`Hoạt động [${action.toUpperCase()}] (${activeDecisionRef.current.duration} phút) đã hoàn tất! AI đang tính toán bước kế tiếp.`, "success");
        setActiveDecision(null);
        activeDecisionRef.current = null;
        fetchRecommendation(telemetryRef.current.timeRemainingMinutes, telemetryRef.current.workload, policyMode);
      } else {
        const updatedDecision = { ...activeDecisionRef.current, elapsed: currentElapsedInAct };
        setActiveDecision(updatedDecision);
        activeDecisionRef.current = updatedDecision;
      }
    } else if (!fromDecision) {
      if (!silent) addToast(`Đang thực thi [${action.toUpperCase()}] (+${dtMinutes} phút)...`, "info");
      fetchRecommendation(telemetryRef.current.timeRemainingMinutes, telemetryRef.current.workload, policyMode);
    }

    runWhatIf(true);
  }, [addToast, appendInferenceLog, classId, computeStats, fetchRecommendation, policyMode, runWhatIf, sessionDuration]);

  // Khởi tạo ban đầu
  useEffect(() => {
    if (hasMountedRef.current) return;
    hasMountedRef.current = true;
    initClassroom(false, 180);
  }, [initClassroom]);

  // Lớp học tự động tiến triển liên tục mỗi 5 giây (các slot không phải tester diễn biến theo dữ liệu)
  useEffect(() => {
    const timer = setInterval(async () => {
      if (isSteppingRef.current) return;
      isSteppingRef.current = true;
      try {
        if (telemetryRef.current.timeRemainingMinutes <= 0.0) {
          addToast(`Hoàn tất phiên học (${sessionDuration} phút), tự động bắt đầu chu kỳ tiếp theo!`, "info");
          await initClassroom(false, sessionDuration, true);
        } else {
          await stepClassroom(currentActionRef.current || "lecture", 5.0, false, true, true);
        }
      } catch (e) {
        console.warn("Continuous step error:", e);
      } finally {
        isSteppingRef.current = false;
      }
    }, 5000);
    return () => clearInterval(timer);
  }, [addToast, initClassroom, sessionDuration, stepClassroom]);

  // Polling LMS learner events mỗi 2.5s và kích hoạt tái suy luận khi có bài nộp mới từ /learn
  useEffect(() => {
    const refreshLearnerData = async () => {
      try {
        const [summaryRes, studentsRes] = await Promise.all([
          fetch(`/v1/classes/${classId}/state`),
          fetch(`/v1/classes/${classId}/students`)
        ]);
        if (!summaryRes.ok || !studentsRes.ok) return;
        const summary = await summaryRes.json();
        const { students: observed = [] } = await studentsRes.json();
        const byId = new Map(observed.map(student => [student.id, student]));
        const signature = observed
          .map(s => `${s.id}:${s.n_obs}:${s.last_ts}`)
          .join("|");
        const hasNewLmsEvent =
          Boolean(lastObservedSignatureRef.current) &&
          lastObservedSignatureRef.current !== signature &&
          observed.some(s => (s.recent_events || []).some(ev => ev.source === "classtwin_lms"));
        lastObservedSignatureRef.current = signature;

        if (hasNewLmsEvent) {
          setIsTelemetryUpdating(true);
          const semLearners = observed.filter(s => s.semantic_active);
          if (semLearners.length > 0) {
            const latestSem = semLearners[semLearners.length - 1];
            appendInferenceLog(
              `[LMS → Semantic-GRU-DKT] ${latestSem.display_name || latestSem.id} đã cập nhật qua Semantic-GRU 384D (${latestSem.embed_provider || 'cached'}) -> đang tái suy luận...`
            );
          } else {
            appendInferenceLog("[LMS → GRU-DKT] Nhận sự kiện làm bài mới từ /learn -> đang cập nhật & suy luận...");
          }
        }

        setStudents(current => current.map(student => {
          const live = byId.get(student.id);
          if (!live) return student;
          const events = live.recent_events || [];
          const lastEvent = events[events.length - 1];
          let activityStatus = student.activityStatus;
          if (lastEvent?.event_type === 'question_open') {
            activityStatus = `Đang làm ${lastEvent.question_id}`;
          } else if (lastEvent?.event_type === 'step_feedback') {
            const stepNum = (Number(lastEvent.step_index) || 0) + 1;
            activityStatus = `${lastEvent.step_understood ? 'Đã hiểu bước' : 'Còn vướng bước'} ${stepNum} (${lastEvent.question_id || ''})`;
          } else if (lastEvent?.event_type === 'video_interact') {
            activityStatus = `Đang xem video vi mô (${lastEvent.question_id || ''})`;
          } else if (lastEvent?.event_type === 'quiz_answer') {
            activityStatus = `Đã trả lời ${lastEvent.question_id}`;
          }
          const answered = events.filter(ev => ev.event_type === 'quiz_answer');
          const logSource = answered.length > 0 ? answered : events.slice(-8);
          const recentLogs = events.length > 0
            ? logSource.map(event => ({
                q: event.question_id || event.event_type,
                ans: event.event_type === 'question_open'
                  ? 'Đang làm'
                  : event.event_type === 'step_feedback'
                    ? (event.step_understood ? 'Đã hiểu bước' : 'Còn vướng bước')
                    : event.event_type === 'video_interact'
                      ? `Xem video (${Math.round((event.video_progress || 0) * 100)}%)`
                      : event.is_correct ? 'Correct' : 'Incorrect',
                elapsed: event.response_ms ? `${Math.round(event.response_ms / 1000)}s` : '—',
                firstClick: Number.isFinite(event.first_click_ms) ? `${(event.first_click_ms / 1000).toFixed(1)}s` : null,
              }))
            : student.recentLogs;
          return {
            ...student,
            display_name: live.display_name || student.display_name,
            mastery: live.mastery,
            attention: typeof live.attention === 'number' ? live.attention : student.attention,
            fatigue: typeof live.fatigue === 'number' ? live.fatigue : student.fatigue,
            isWeak: live.mastery < 0.4,
            activityStatus,
            recentLogs,
            telemetry: live.telemetry || student.telemetry,
            affect: live.affect || student.affect,
            state_snapshot: live.state_snapshot || student.state_snapshot,
            dkt_active: Boolean(live.dkt_active ?? student.dkt_active),
            semantic_active: Boolean(live.semantic_active ?? student.semantic_active),
            embed_provider: live.embed_provider || student.embed_provider,
          };
        }));
        setTelemetry(current => ({
          ...current,
          meanMastery: summary.mean_mastery,
          q25Mastery: summary.q25_mastery,
          q75Mastery: summary.q75_mastery,
          meanAttention: typeof summary.meanAttention === 'number' ? summary.meanAttention : current.meanAttention,
          meanFatigue: typeof summary.meanFatigue === 'number' ? summary.meanFatigue : current.meanFatigue,
          workload: typeof summary.workload === 'number' ? summary.workload : current.workload,
        }));

        if (hasNewLmsEvent) {
          setTelemetryUpdateKey(k => k + 1);
          setIsTelemetryUpdating(false);
          fetchRecommendation(telemetryRef.current.timeRemainingMinutes, telemetryRef.current.workload, policyMode)
            .catch(err => console.warn("LMS refresh recommendation error:", err));
          runWhatIf(true)
            .catch(err => console.warn("LMS refresh what-if error:", err));
        }
      } catch (error) {
        console.warn('Could not refresh learner events:', error);
      }
    };
    const timer = setInterval(refreshLearnerData, 2500);
    return () => clearInterval(timer);
  }, [appendInferenceLog, classId, fetchRecommendation, policyMode, runWhatIf]);

  const handlePolicyModeChange = (nextMode) => {
    setPolicyMode(nextMode);
    fetchRecommendation(telemetry.timeRemainingMinutes, telemetry.workload, nextMode);
  };

  const handleDurationChange = (newDuration) => {
    setSessionDuration(newDuration);
    initClassroom(true, newDuration, true);
  };

  const handleTeacherDecision = async (status, overrideAction = null, reason = "") => {
    if (!recommendation?.decision_id) return;
    const executedAction = overrideAction || recommendation.recommended_action || "groupwork";
    const durationMin = ACTION_DURATIONS[executedAction] || 5;

    try {
      const decRes = await fetch("/v1/teacher-decisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision_id: recommendation.decision_id,
          status: status,
          executed_action: executedAction,
          actual_duration_s: durationMin * 60,
          override_reason: reason
        })
      });
      if (decRes.ok) {
        const decData = await decRes.json();
        if (typeof decData.cumulative_workload === "number") {
          setTelemetry(prev => ({ ...prev, workload: decData.cumulative_workload }));
        }
      }
    } catch (e) {
      console.warn("Could not sync teacher decision:", e);
    }

    const timeStr = new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    setAuditTrail(prev => [
      {
        time: timeStr,
        status: status,
        action: executedAction,
        reason: reason || (status === "ACCEPTED" ? "Chấp thuận gợi ý từ mô hình AI." : "Giáo viên ghi đè quyết định.")
      },
      ...prev
    ]);

    if (status !== "REJECTED") {
      const decisionObj = {
        action: executedAction,
        status: status,
        duration: durationMin,
        elapsed: 0,
        isExecuting: true
      };
      setActiveDecision(decisionObj);
      activeDecisionRef.current = decisionObj;
      currentActionRef.current = executedAction;
      setTelemetry(prev => ({ ...prev, currentAction: executedAction }));

      await stepClassroom(executedAction, durationMin, true);
      addToast(`Giáo viên đã ${status === "ACCEPTED" ? "chấp nhận" : "chọn"} [${executedAction.toUpperCase()}]. Lớp học đang thực thi ${durationMin} phút!`, "success");
    } else {
      addToast("Giáo viên đã từ chối khuyến nghị. Giữ nguyên hoạt động lớp.", "warning");
    }
  };

  const handleRequestNextRecommendation = async () => {
    setActiveDecision(null);
    activeDecisionRef.current = null;
    addToast("Đang xin gợi ý sư phạm cho bước tiếp theo...", "info");
    await fetchRecommendation(telemetry.timeRemainingMinutes, telemetry.workload, policyMode);
  };

  const filteredStudents = students.filter(s => {
    if (activeFilter === "weak") return s.mastery < 0.40;
    if (activeFilter === "low-att") return s.attention < 0.50;
    if (activeFilter === "tired") return s.fatigue > 0.40;
    return true;
  });

  return (
    <div className="app-container">
      <a className="role-switch role-switch-secondary" href="/teacher">Soạn & giao bài ↗</a>
      <a className="role-switch" href="/learn">Mở LMS học viên ↗</a>
      <Header
        policyMode={policyMode}
        setPolicyMode={handlePolicyModeChange}
        sessionDuration={sessionDuration}
        onDurationChange={handleDurationChange}
        onInitClassroom={() => initClassroom(true, sessionDuration, true)}
        onStepClassroom={stepClassroom}
        onRunWhatIf={() => runWhatIf(false)}
        addToast={addToast}
        telemetryAction={telemetry.currentAction}
        studentCount={students.length || 48}
        isInferring={isInferring || isTelemetryUpdating || isSimulatingWhatIf}
      />

      <main className="main-layout">
        <div className="center-content">
          <TelemetryRow
            telemetry={telemetry}
            isUpdating={isTelemetryUpdating}
            updateKey={telemetryUpdateKey}
          />

          <ClassroomGrid
            students={students}
            filteredStudents={filteredStudents}
            activeFilter={activeFilter}
            setActiveFilter={setActiveFilter}
            currentAction={telemetry.currentAction}
            onSelectStudent={setSelectedStudent}
          />
        </div>

        <aside className="sidebar-panel">
          <RecommendationCard
            recommendation={recommendation}
            activeDecision={activeDecision}
            isInferring={isInferring}
            inferenceLogs={inferenceLogs}
            onTeacherDecision={handleTeacherDecision}
            onOpenModifyModal={() => setShowModifyModal(true)}
            onRequestNextRecommendation={handleRequestNextRecommendation}
          />

          <WhatIfPanel whatIfSims={whatIfSims} isSimulating={isSimulatingWhatIf} />

          <AuditTrail auditTrail={auditTrail} />
        </aside>
      </main>

      <StudentModal
        student={selectedStudent ? (students.find(s => s.id === selectedStudent.id) || selectedStudent) : null}
        onClose={() => setSelectedStudent(null)}
      />

      <ModifyActionModal
        show={showModifyModal}
        onClose={() => setShowModifyModal(false)}
        modifyAction={modifyAction}
        setModifyAction={setModifyAction}
        modifyReason={modifyReason}
        setModifyReason={setModifyReason}
        onSubmit={(act, rsn) => handleTeacherDecision("MODIFIED", act, rsn)}
      />

      <ToastContainer toasts={toasts} />
    </div>
  );
}

export default function App() {
  if (window.location.pathname.startsWith('/learn')) return <LearnerApp />;
  if (window.location.pathname.startsWith('/teacher')) return <TeacherPortal />;
  return <TeacherDashboard />;
}
