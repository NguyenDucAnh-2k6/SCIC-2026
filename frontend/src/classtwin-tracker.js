/**
 * classtwin-tracker.js
 * Client-side behavioral & affective telemetry tracker covering:
 * - UC1 (Group 1): Concept Check latency (first_click_ms), response_ms, attempts
 * - UC2 (Group 2): Micro-video progress & window focus / visibility tracking
 * - UC3 (Group 3): Privacy-by-design mouse sampling (100ms) -> Cursor Jitter, Dwell Time & Baker-Ryan Affect
 * - UC7 (Group 7 - OULAD): Session VLE clickstream intensity & submission regularity
 * - UC4 (Group 8 - Bridge to Algebra): Step-level transaction metrics (Correct First Attempt, Incorrects, Hints, Step Duration)
 */

export function createClassTwinTracker() {
  const state = {
    sessionStartPerf: performance.now(),
    questionStartPerf: performance.now(),
    firstClickPerf: null,
    attempts: 0,
    lastChoiceIndex: null,
    hintsUsed: 0,
    stepFeedbackByIndex: {}, // stepIndex -> boolean (true: Đã hiểu, false: Còn vướng)
    stepLatenciesMs: [],
    lastStepOpenedPerf: performance.now(),
    vleClicks: 0,
    completedQuestions: new Set(),
    mouseHistory: [],
    lastMouseSamplePerf: 0,
    clickCount: 0,
    blurStartPerf: null,
    totalBlurMs: 0,
    focusEventsCount: 0,
    videoWatchSec: 0,
    videoTotalSec: 134,
    videoInteracted: false,
  };

  const resetQuestion = () => {
    const now = performance.now();
    state.questionStartPerf = now;
    state.lastStepOpenedPerf = now;
    state.firstClickPerf = null;
    state.attempts = 0;
    state.lastChoiceIndex = null;
    state.hintsUsed = 0;
    state.stepFeedbackByIndex = {};
    state.stepLatenciesMs = [];
    state.mouseHistory = [];
    state.clickCount = 0;
    state.vleClicks += 1; // opening a question counts as a VLE resource interaction
  };

  const recordFirstInteraction = () => {
    if (state.firstClickPerf === null) {
      state.firstClickPerf = performance.now();
    }
  };

  const recordOptionClick = (choiceIndex) => {
    recordFirstInteraction();
    state.clickCount += 1;
    state.vleClicks += 1;
    if (state.lastChoiceIndex !== choiceIndex) {
      state.attempts += 1;
      state.lastChoiceIndex = choiceIndex;
    }
  };

  const recordHint = () => {
    const now = performance.now();
    recordFirstInteraction();
    state.clickCount += 1;
    state.vleClicks += 1;
    state.hintsUsed += 1;
    state.stepLatenciesMs.push(Math.max(0, Math.round(now - state.lastStepOpenedPerf)));
    state.lastStepOpenedPerf = now;
  };

  /**
   * Bridge to Algebra step-level outcome:
   * stores exactly one state per stepIndex so toggling "Đã hiểu" <-> "Còn vướng"
   * updates that step cleanly instead of inflating step count.
   */
  const recordStepOutcome = (stepIndex, isUnderstood) => {
    const now = performance.now();
    const key = Number.isInteger(stepIndex) ? stepIndex : Math.max(0, state.hintsUsed - 1);
    state.vleClicks += 1;
    state.stepFeedbackByIndex[key] = Boolean(isUnderstood);
    state.stepLatenciesMs.push(Math.max(0, Math.round(now - state.lastStepOpenedPerf)));
    state.lastStepOpenedPerf = now;
  };

  const recordSubmission = (questionId) => {
    if (questionId) {
      state.completedQuestions.add(questionId);
    }
    state.vleClicks += 1;
  };

  const recordMouseSample = (x, y) => {
    const now = performance.now();
    if (now - state.lastMouseSamplePerf < 100) {
      return;
    }
    state.lastMouseSamplePerf = now;
    state.mouseHistory.push({ x, y, t: now });
    if (state.mouseHistory.length > 25) {
      state.mouseHistory.shift();
    }
  };

  const recordFocusState = (isHidden) => {
    const now = performance.now();
    state.focusEventsCount += 1;
    if (isHidden) {
      if (state.blurStartPerf === null) {
        state.blurStartPerf = now;
      }
    } else if (state.blurStartPerf !== null) {
      state.totalBlurMs += Math.max(0, now - state.blurStartPerf);
      state.blurStartPerf = null;
    }
  };

  const updateVideoProgress = (currentSec, totalSec = 134, countClick = false) => {
    state.videoInteracted = true;
    state.videoTotalSec = Math.max(1, totalSec);
    state.videoWatchSec = Math.max(state.videoWatchSec, Math.min(state.videoTotalSec, currentSec));
    if (countClick) {
      state.vleClicks += 1;
    }
  };

  const computeBakerRyanAffect = (focusRatio, stepErrorRatePreview) => {
    let jitter = 1.0;
    if (state.mouseHistory.length >= 3) {
      let totalDist = 0;
      for (let i = 1; i < state.mouseHistory.length; i += 1) {
        totalDist += Math.hypot(
          state.mouseHistory[i].x - state.mouseHistory[i - 1].x,
          state.mouseHistory[i].y - state.mouseHistory[i - 1].y,
        );
      }
      const first = state.mouseHistory[0];
      const last = state.mouseHistory[state.mouseHistory.length - 1];
      const directDist = Math.hypot(last.x - first.x, last.y - first.y);
      jitter = directDist > 10 ? totalDist / directDist : 1.0;
    }

    const dwellMs = Math.round(performance.now() - state.questionStartPerf);
    const activeBlurMs =
      state.totalBlurMs + (state.blurStartPerf !== null ? performance.now() - state.blurStartPerf : 0);

    const stepStruggleBoost = stepErrorRatePreview !== undefined ? stepErrorRatePreview * 0.22 : 0.0;
    const rawFrustrated =
      0.08 + (jitter > 3.2 ? 0.34 : 0.0) + Math.min(0.25, state.hintsUsed * 0.08) + Math.max(0, state.attempts - 1) * 0.08 + stepStruggleBoost;
    const rawConfused =
      0.11 + (jitter > 1.9 && jitter <= 3.2 ? 0.24 : 0.0) + (dwellMs > 25000 ? 0.16 : 0.0) + stepStruggleBoost * 0.8;
    const rawBored =
      0.09 + (activeBlurMs > 5000 ? 0.36 : 0.0) + (1.0 - focusRatio) * 0.22;
    const rawConcentrating =
      0.24 + 0.45 * focusRatio + (jitter <= 1.9 && activeBlurMs < 2000 ? 0.16 : 0.0);

    const sum = rawFrustrated + rawConfused + rawBored + rawConcentrating;
    return {
      cursorJitter: Number(jitter.toFixed(3)),
      dwellMs,
      prob_frustrated: Number((rawFrustrated / sum).toFixed(4)),
      prob_confused: Number((rawConfused / sum).toFixed(4)),
      prob_concentrating: Number((rawConcentrating / sum).toFixed(4)),
      prob_bored: Number((rawBored / sum).toFixed(4)),
    };
  };

  const getStepSummary = () => {
    const feedbackValues = Object.values(state.stepFeedbackByIndex);
    const stuckSteps = feedbackValues.filter(v => v === false).length;
    const understoodSteps = feedbackValues.filter(v => v === true).length;
    const incorrectSelections = Math.max(0, state.attempts - 1);
    const totalStepTransactions = feedbackValues.length + (incorrectSelections > 0 ? 1 : 0);
    const stepErrorRate = totalStepTransactions > 0
      ? Number(Math.min(1.0, (stuckSteps + (incorrectSelections > 0 ? 0.5 : 0)) / totalStepTransactions).toFixed(3))
      : undefined;
    const meanStepLatencyMs = state.stepLatenciesMs.length > 0
      ? Math.round(state.stepLatenciesMs.reduce((a, b) => a + b, 0) / state.stepLatenciesMs.length)
      : undefined;
    return {
      stepCount: feedbackValues.length,
      stuckSteps,
      understoodSteps,
      stepErrorRate,
      meanStepLatencyMs,
    };
  };

  const getTelemetrySnapshot = () => {
    const now = performance.now();
    const responseMs = Math.max(0, Math.round(now - state.questionStartPerf));
    const firstClickMs =
      state.firstClickPerf === null ? undefined : Math.max(0, Math.round(state.firstClickPerf - state.questionStartPerf));
    const sessionMs = Math.max(1000, now - state.sessionStartPerf);
    const activeBlurMs =
      state.totalBlurMs + (state.blurStartPerf !== null ? now - state.blurStartPerf : 0);
    const focusRatio = Number(Math.max(0.15, Math.min(1.0, 1.0 - activeBlurMs / sessionMs)).toFixed(3));
    const fatigueEstimate = Number(Math.min(1.0, 0.10 + sessionMs / 600000 + state.hintsUsed * 0.04).toFixed(3));

    const stepSummary = getStepSummary();
    const affect = computeBakerRyanAffect(focusRatio, stepSummary.stepErrorRate);
    const hasMouseOrFocus = state.mouseHistory.length >= 3 || state.focusEventsCount > 0;

    return {
      response_ms: responseMs,
      first_click_ms: firstClickMs,
      attempts: Math.max(1, state.attempts),
      hints_used: state.hintsUsed,
      vle_clicks: state.vleClicks,
      completed_questions: state.completedQuestions.size,
      video_progress: state.videoInteracted
        ? Number(Math.min(1.0, state.videoWatchSec / state.videoTotalSec).toFixed(3))
        : undefined,
      focus_ratio: focusRatio,
      session_fatigue_estimate: fatigueEstimate,
      cursor_jitter: hasMouseOrFocus ? affect.cursorJitter : undefined,
      dwell_ms: affect.dwellMs,
      prob_frustrated: hasMouseOrFocus ? affect.prob_frustrated : undefined,
      prob_confused: hasMouseOrFocus ? affect.prob_confused : undefined,
      prob_concentrating: hasMouseOrFocus ? affect.prob_concentrating : undefined,
      prob_bored: hasMouseOrFocus ? affect.prob_bored : undefined,
      step_error_rate: stepSummary.stepErrorRate,
      step_feedback: stepSummary.stepCount > 0
        ? (stepSummary.stuckSteps > 0 ? `Còn vướng (${stepSummary.stuckSteps}/${stepSummary.stepCount})` : `Đã hiểu (${stepSummary.understoodSteps}/${stepSummary.stepCount})`)
        : undefined,
      livePreview: {
        focusRatio,
        cursorJitter: affect.cursorJitter,
        videoProgress: Number(Math.min(1.0, state.videoWatchSec / state.videoTotalSec).toFixed(2)),
        attempts: Math.max(1, state.attempts),
        vleClicks: state.vleClicks,
        probConcentrating: affect.prob_concentrating,
        probConfused: affect.prob_confused,
        probFrustrated: affect.prob_frustrated,
        probBored: affect.prob_bored,
      },
    };
  };

  return {
    resetQuestion,
    recordFirstInteraction,
    recordOptionClick,
    recordHint,
    recordStepOutcome,
    recordSubmission,
    recordMouseSample,
    recordFocusState,
    updateVideoProgress,
    getTelemetrySnapshot,
  };
}
