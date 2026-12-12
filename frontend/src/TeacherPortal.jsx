import { useEffect, useState } from 'react';
import './TeacherPortal.css';

const SUPPORTED_SKILL_GROUPS = [
  {
    id: 'algebra',
    label: 'Đại số & PT',
    topic: 'Đại số',
    skills: [
      { id: 'linear-12', label: 'Phương trình 1–2 bước', tags: ['Phương trình bậc nhất', 'Equation Solving Two or Fewer Steps'] },
      { id: 'linear-multi', label: 'Phương trình nhiều bước', tags: ['Phương trình nhiều bước', 'Equation Solving More Than Two Steps'] },
      { id: 'distributive', label: 'Phân phối & Thu gọn', tags: ['Thu gọn biểu thức đại số', 'Distributive Property', 'Combining Like Terms'] },
      { id: 'patterns', label: 'Biểu thức & Quy luật', tags: ['Write expression', 'Pattern Matching Solving'] },
    ],
  },
  {
    id: 'arithmetic',
    label: 'Số học & Nguyên',
    topic: 'Số học',
    skills: [
      { id: 'integers', label: 'Phép tính số nguyên', tags: ['Số nguyên', 'Addition and Subtraction Integers', 'Multiplication and Division Integers'] },
      { id: 'abs', label: 'Giá trị tuyệt đối', tags: ['Giá trị tuyệt đối', 'Absolute Value'] },
      { id: 'gcf-lcm', label: 'ƯCLN & BCNN', tags: ['Ước chung lớn nhất', 'Bội chung nhỏ nhất', 'GCF', 'LCM'] },
    ],
  },
  {
    id: 'fractions',
    label: 'Phân số & %',
    topic: 'Phân số & Tỉ lệ',
    skills: [
      { id: 'percent', label: 'Tỷ lệ phần trăm (%)', tags: ['Tỷ lệ phần trăm', 'Percent Of', 'Finding Percents'] },
      { id: 'convert-fdp', label: 'Quy đổi Phân số – Thập phân – %', tags: ['Quy đổi phân số', 'Conversion of Fraction Decimals Percents'] },
      { id: 'frac-ops', label: 'Cộng trừ & So sánh phân số', tags: ['Phân số', 'Addition and Subtraction Fractions', 'Ordering Fractions'] },
      { id: 'proportion', label: 'Tỉ lệ thức', tags: ['Tỉ lệ thức', 'Proportion'] },
    ],
  },
  {
    id: 'geometry',
    label: 'Hình học',
    topic: 'Hình học',
    skills: [
      { id: 'area', label: 'Diện tích (CN / Tam giác / Thang)', tags: ['Diện tích hình học', 'Area Rectangle', 'Area Triangle', 'Area Trapezoid'] },
      { id: 'volume', label: 'Thể tích (Hộp / Trụ)', tags: ['Thể tích', 'Volume Rectangular Prism', 'Volume Cylinder'] },
      { id: 'angles', label: 'Góc & Cặp góc', tags: ['Góc hình học', 'Angles', 'Angle Pairs'] },
    ],
  },
  {
    id: 'functions',
    label: 'Hàm số & Đồ thị',
    topic: 'Hàm số',
    skills: [
      { id: 'slope', label: 'Hệ số góc & Hàm bậc nhất', tags: ['Hàm số bậc nhất', 'Slope Intercept and Linear Functions'] },
      { id: 'graphing', label: 'Tọa độ góc phần tư I', tags: ['Đồ thị tọa độ', 'First Quadrant Graphing'] },
    ],
  },
  {
    id: 'probability',
    label: 'Xác suất & Tập hợp',
    topic: 'Xác suất',
    skills: [
      { id: 'prob', label: 'Xác suất biến cố đơn / kép', tags: ['Xác suất', 'Probability of a Single Event', 'Probability of Two Distinct Events'] },
      { id: 'stats', label: 'Thống kê (TB / Trung vị / Mốt)', tags: ['Thống kê', 'Statistics'] },
      { id: 'venn', label: 'Biểu đồ Venn & Tập hợp', tags: ['Biểu đồ Venn', 'Tập hợp', 'Venn Diagram', 'Sets'] },
    ],
  },
];

const SKILL_ITEM_BY_ID = Object.fromEntries(
  SUPPORTED_SKILL_GROUPS.flatMap(group =>
    group.skills.map(skill => [skill.id, { ...skill, groupTopic: group.topic }])
  )
);

const emptyDraft = { topic: 'Đại số', selectedSkillIds: [], skillsText: '', prompt: '', options: ['', '', '', ''], correct_index: 0, explanation: '', hintsText: '' };

export default function TeacherPortal() {
  const [questions, setQuestions] = useState([]);
  const [selected, setSelected] = useState([]);
  const [activeSkillGroupId, setActiveSkillGroupId] = useState('algebra');
  const [bankGroupFilter, setBankGroupFilter] = useState('all');
  const [bankSearch, setBankSearch] = useState('');
  const [draft, setDraft] = useState(emptyDraft);
  const [title, setTitle] = useState('Bài tập mới');
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const loadQuestions = async () => {
    const response = await fetch('/v1/teacher/questions');
    if (!response.ok) throw new Error('Không tải được ngân hàng câu hỏi.');
    const data = await response.json();
    setQuestions(data.questions || []);
  };

  useEffect(() => {
    loadQuestions().catch(reason => setError(reason.message));
  }, []);

  const activeSkillGroup = SUPPORTED_SKILL_GROUPS.find(group => group.id === activeSkillGroupId) || SUPPORTED_SKILL_GROUPS[0];

  const handleSelectGroup = group => {
    setActiveSkillGroupId(group.id);
    setDraft(current => ({ ...current, topic: group.topic }));
  };

  const toggleSkillPreset = skillId => {
    const item = SKILL_ITEM_BY_ID[skillId];
    setDraft(current => {
      const exists = current.selectedSkillIds.includes(skillId);
      const nextIds = exists
        ? current.selectedSkillIds.filter(id => id !== skillId)
        : [...current.selectedSkillIds, skillId];
      return {
        ...current,
        topic: !exists && item ? item.groupTopic : current.topic,
        selectedSkillIds: nextIds,
      };
    });
  };

  const saveQuestion = async event => {
    event.preventDefault();
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const hints = draft.hintsText
        .split('\n')
        .map(line => line.trim())
        .filter(Boolean);
      const presetSkills = draft.selectedSkillIds.flatMap(id => SKILL_ITEM_BY_ID[id]?.tags || []);
      const customSkills = draft.skillsText
        .split(',')
        .map(item => item.trim())
        .filter(Boolean);
      const skills = [...new Set([...presetSkills, ...customSkills])];
      const response = await fetch('/v1/teacher/questions', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topic: draft.topic,
          skills,
          prompt: draft.prompt,
          options: draft.options.map(option => option.trim()),
          correct_index: draft.correct_index,
          explanation: draft.explanation,
          hints,
        })
      });
      if (!response.ok) {
        const body = await response.json();
        throw new Error(body.detail || 'Không lưu được câu hỏi.');
      }
      const question = await response.json();
      setQuestions(current => [...current, question]);
      setSelected(current => [...new Set([...current, question.id])]);
      setDraft({ ...emptyDraft, topic: activeSkillGroup.topic });
      const embedDesc = question.embed_provider === 'remote_embed_service' || question.embed_provider === 'hf_inference_api'
        ? `Embedding thật (${question.embed_provider})`
        : 'Vector fallback cục bộ (chưa kết nối remote embed)';
      setMessage(`Đã lưu câu hỏi vào ngân hàng · ${embedDesc}.`);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  };

  const publishAssignment = async () => {
    setBusy(true);
    setError('');
    setMessage('');
    try {
      const response = await fetch('/v1/teacher/assignments', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ class_id: 'class_scic_01', title, question_ids: selected })
      });
      if (!response.ok) {
        const body = await response.json();
        throw new Error(body.detail || 'Không giao được bài.');
      }
      const assignment = await response.json();
      setMessage(`Đã giao “${assignment.title}” gồm ${assignment.questions.length} câu. Học sinh có thể mở LMS để làm bài.`);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  };

  const updateOption = (index, value) => setDraft(current => ({ ...current, options: current.options.map((option, optionIndex) => optionIndex === index ? value : option) }));

  const matchGroup = (question, group) => {
    const topicLower = (question.topic || '').toLowerCase();
    if (topicLower === group.topic.toLowerCase()) return true;
    const tagSet = new Set(group.skills.flatMap(s => s.tags.map(t => t.toLowerCase())));
    return (question.skills || []).some(sk => tagSet.has(String(sk).toLowerCase()));
  };

  const searchLower = bankSearch.trim().toLowerCase();
  const groupCounts = Object.fromEntries(
    SUPPORTED_SKILL_GROUPS.map(g => [g.id, questions.filter(q => matchGroup(q, g)).length])
  );
  const filteredQuestions = questions.filter(q => {
    if (bankGroupFilter !== 'all') {
      const grp = SUPPORTED_SKILL_GROUPS.find(g => g.id === bankGroupFilter);
      if (grp && !matchGroup(q, grp)) return false;
    }
    if (!searchLower) return true;
    const hay = `${q.topic || ''} ${q.prompt || ''} ${(q.skills || []).join(' ')}`.toLowerCase();
    return hay.includes(searchLower);
  });

  const selectQuickBatch = count => {
    const picks = filteredQuestions.slice(0, count).map(q => q.id);
    setSelected(current => [...new Set([...current, ...picks])]);
  };

  return (
    <div className="teacher-page">
      <header className="teacher-header">
        <a href="/teacher" className="teacher-brand"><span>CT</span><div>ClassTwin <small>TEACHER WORKSPACE</small></div></a>
        <nav><a href="/">Digital Twin</a><a href="/learn">Mở LMS ↗</a></nav>
      </header>
      <main className="teacher-shell">
        <div className="teacher-intro"><div><div className="teacher-eyebrow">LỚP SCIC · CLASS_SCIC_01</div><h1>Soạn & giao bài</h1><p>Tạo câu hỏi, chọn nội dung và gửi bài tập đến không gian học tập của học sinh.</p></div><div className="teacher-live"><i/> API CLASSROOM ONLINE</div></div>
        <div className="teacher-columns">
          <section className="teacher-panel question-authoring">
            <div className="teacher-panel-title"><span className="step-number">01</span><div><h2>Tạo câu hỏi</h2><p>Câu hỏi được lưu vào ngân hàng để dùng lại.</p></div></div>
            <form onSubmit={saveQuestion}>
              <div className="skill-picker-box">
                <div className="skill-picker-header">
                  <span>Nhóm kỹ năng Toán đã train (Semantic-GRU)</span>
                  <small>{draft.selectedSkillIds.length} đã bật</small>
                </div>
                <div className="skill-group-tabs" role="tablist" aria-label="Nhóm kỹ năng Toán được hỗ trợ">
                  {SUPPORTED_SKILL_GROUPS.map(group => {
                    const countInGroup = group.skills.filter(item => draft.selectedSkillIds.includes(item.id)).length;
                    return (
                      <button
                        key={group.id}
                        type="button"
                        role="tab"
                        aria-selected={activeSkillGroup.id === group.id}
                        className={`skill-group-tab ${activeSkillGroup.id === group.id ? 'active' : ''}`}
                        onClick={() => handleSelectGroup(group)}
                      >
                        {group.label}
                        {countInGroup > 0 && <b>{countInGroup}</b>}
                      </button>
                    );
                  })}
                </div>
                <div className="skill-toggle-chips">
                  {activeSkillGroup.skills.map(skill => {
                    const isOn = draft.selectedSkillIds.includes(skill.id);
                    return (
                      <button
                        key={skill.id}
                        type="button"
                        aria-pressed={isOn}
                        className={`skill-chip ${isOn ? 'active' : ''}`}
                        onClick={() => toggleSkillPreset(skill.id)}
                      >
                        <span>{isOn ? '✓' : '+'}</span> {skill.label}
                      </button>
                    );
                  })}
                </div>
              </div>
              <label>Chủ đề<input value={draft.topic} onChange={event => setDraft(current => ({ ...current, topic: event.target.value }))} required /></label>
              <label>Kỹ năng bổ sung (tùy chọn, cách nhau bằng dấu phẩy)<input value={draft.skillsText} onChange={event => setDraft(current => ({ ...current, skillsText: event.target.value }))} placeholder="Ví dụ: Phương trình chứa dấu ngoặc, Biến đổi tương đương" /></label>
              <label>Nội dung câu hỏi<textarea value={draft.prompt} onChange={event => setDraft(current => ({ ...current, prompt: event.target.value }))} placeholder="Nhập nội dung câu hỏi…" required minLength={5} /></label>
              <div className="options-title"><span>Các lựa chọn</span><small>Chọn đáp án đúng</small></div>
              <div className="teacher-options">
                {draft.options.map((option, index) => <div className="teacher-option-row" key={index}><input type="radio" name="correct-option" checked={draft.correct_index === index} onChange={() => setDraft(current => ({ ...current, correct_index: index }))} aria-label={`Chọn lựa chọn ${index + 1} là đáp án đúng`} /><span>{String.fromCharCode(65 + index)}</span><input value={option} onChange={event => updateOption(index, event.target.value)} placeholder={`Lựa chọn ${String.fromCharCode(65 + index)}`} required /></div>)}
              </div>
              <label>Giải thích đáp án<input value={draft.explanation} onChange={event => setDraft(current => ({ ...current, explanation: event.target.value }))} placeholder="Giải thích ngắn cho học sinh" /></label>
              <label>Gợi ý từng bước (tùy chọn, mỗi dòng 1 bước)<textarea value={draft.hintsText} onChange={event => setDraft(current => ({ ...current, hintsText: event.target.value }))} placeholder="Ví dụ:&#10;Bước 1: Chuyển hằng số sang vế phải&#10;Bước 2: Chia hai vế cho hệ số của x" rows={2} /></label>
              <button className="teacher-primary" disabled={busy}>{busy ? 'Đang lưu…' : 'Lưu câu hỏi'} <span>→</span></button>
            </form>
          </section>

          <section className="teacher-panel assignment-builder">
            <div className="teacher-panel-title"><span className="step-number">02</span><div><h2>Chọn câu hỏi & giao bài</h2><p>Học sinh sẽ nhận bài đang hoạt động trong LMS.</p></div></div>
            <label>Tên bài tập<input value={title} onChange={event => setTitle(event.target.value)} /></label>
            <div className="bank-heading"><span>NGÂN HÀNG CÂU HỎI ({filteredQuestions.length}/{questions.length})</span><span>{selected.length} ĐÃ CHỌN</span></div>
            <div className="bank-filter-bar">
              <div className="skill-group-tabs" role="tablist" aria-label="Lọc câu hỏi theo nhóm kỹ năng">
                <button
                  type="button"
                  role="tab"
                  aria-selected={bankGroupFilter === 'all'}
                  className={`skill-group-tab ${bankGroupFilter === 'all' ? 'active' : ''}`}
                  onClick={() => setBankGroupFilter('all')}
                >
                  Tất cả <b>{questions.length}</b>
                </button>
                {SUPPORTED_SKILL_GROUPS.map(group => (
                  <button
                    key={group.id}
                    type="button"
                    role="tab"
                    aria-selected={bankGroupFilter === group.id}
                    className={`skill-group-tab ${bankGroupFilter === group.id ? 'active' : ''}`}
                    onClick={() => setBankGroupFilter(group.id)}
                  >
                    {group.label} <b>{groupCounts[group.id] || 0}</b>
                  </button>
                ))}
              </div>
              <div className="bank-tools-row">
                <input
                  type="search"
                  className="bank-search-input"
                  value={bankSearch}
                  onChange={event => setBankSearch(event.target.value)}
                  placeholder="Tìm theo từ khóa hoặc kỹ năng..."
                />
                <button type="button" className="bank-quick-btn" onClick={() => selectQuickBatch(5)} disabled={!filteredQuestions.length}>
                  +5 câu nhóm này
                </button>
                {selected.length > 0 && (
                  <button type="button" className="bank-quick-btn subtle" onClick={() => setSelected([])}>
                    Bỏ chọn
                  </button>
                )}
              </div>
            </div>
            <div className="question-bank">
              {filteredQuestions.map(question => <label className={`bank-question ${selected.includes(question.id) ? 'checked' : ''}`} key={question.id}>
                <input type="checkbox" checked={selected.includes(question.id)} onChange={event => setSelected(current => event.target.checked ? [...current, question.id] : current.filter(id => id !== question.id))} />
                <span><small>{question.topic}{question.skills?.length ? ` · ${question.skills.join(', ')}` : ''}</small><b>{question.prompt}</b><em>{question.options.length} lựa chọn · {question.has_embedding ? '✓ Semantic 384D' : 'Hash fallback'}{question.image_url ? ' · 🖼️ Có hình' : ''}</em></span>
              </label>)}
              {!filteredQuestions.length && <p className="bank-empty">Không có câu hỏi nào khớp bộ lọc hiện tại.</p>}
            </div>
            {error && <div className="teacher-alert error">{error}</div>}
            {message && <div className="teacher-alert success">{message} <a href="/learn">Mở LMS →</a></div>}
            <button className="teacher-publish" onClick={publishAssignment} disabled={busy || !selected.length || !title.trim()}><span>Giao bài cho lớp</span><b>↗</b></button>
            <div className="teacher-footnote">Học viên demo chọn tên từ danh sách lớp. Câu trả lời được chấm ở backend và gửi đến ClassTwin.</div>
          </section>
        </div>
      </main>
    </div>
  );
}
