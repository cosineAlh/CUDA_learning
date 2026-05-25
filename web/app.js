const PROGRESS_STORAGE_KEY = "cuda_learning_progress_v2";

const state = {
  exercises: [],
  activeId: null,
  dirty: false,
  passedMap: loadPassedMap(),
};

const elements = {
  list: document.getElementById("exercise-list"),
  title: document.getElementById("exercise-title"),
  summary: document.getElementById("exercise-summary"),
  difficulty: document.getElementById("difficulty-badge"),
  runtimeNote: document.getElementById("runtime-note"),
  diagramPanel: document.getElementById("diagram-panel"),
  lesson: document.getElementById("lesson-content"),
  task: document.getElementById("task-content"),
  concepts: document.getElementById("concept-list"),
  hints: document.getElementById("hint-list"),
  editor: document.getElementById("code-editor"),
  highlightLayer: document.getElementById("highlight-layer"),
  output: document.getElementById("output-box"),
  resultBadge: document.getElementById("result-badge"),
  saveStatus: document.getElementById("save-status"),
  runButton: document.getElementById("run-button"),
  saveButton: document.getElementById("save-button"),
  resetButton: document.getElementById("reset-button"),
  resetProgressButton: document.getElementById("reset-progress-button"),
  solutionButton: document.getElementById("solution-button"),
  solutionBox: document.getElementById("solution-box"),
  solutionStatus: document.getElementById("solution-status"),
  benchmarkPanel: document.getElementById("benchmark-panel"),
  benchmarkNaive: document.getElementById("benchmark-naive"),
  benchmarkOptimized: document.getElementById("benchmark-optimized"),
  benchmarkSpeedup: document.getElementById("benchmark-speedup"),
  benchmarkCaption: document.getElementById("benchmark-caption"),
  diagnosisPanel: document.getElementById("diagnosis-panel"),
  diagnosisBox: document.getElementById("diagnosis-box"),
  progressCount: document.getElementById("progress-count"),
  progressPercent: document.getElementById("progress-percent"),
  progressFill: document.getElementById("progress-fill"),
  progressCaption: document.getElementById("progress-caption"),
};

function loadPassedMap() {
  try {
    return JSON.parse(localStorage.getItem(PROGRESS_STORAGE_KEY) || "{}");
  } catch {
    return {};
  }
}

function savePassedMap() {
  localStorage.setItem(PROGRESS_STORAGE_KEY, JSON.stringify(state.passedMap));
}

function clearPassedMap() {
  localStorage.removeItem(PROGRESS_STORAGE_KEY);
  state.passedMap = {};
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || `Request failed: ${response.status}`);
  }
  return data;
}

function setSaveStatus(text) {
  elements.saveStatus.textContent = text;
}

function setResult(kind, text) {
  elements.resultBadge.className = `result-badge ${kind}`;
  elements.resultBadge.textContent = text;
}

function updateProgress() {
  const total = state.exercises.length;
  const passed = state.exercises.filter((exercise) => state.passedMap[exercise.id]).length;
  const percent = total === 0 ? 0 : Math.round((passed / total) * 100);

  elements.progressCount.textContent = `${passed} / ${total}`;
  elements.progressPercent.textContent = `${percent}%`;
  elements.progressFill.style.width = `${percent}%`;

  if (passed === 0) {
    elements.progressCaption.textContent = "从第一题开始，把基础索引打稳。";
  } else if (passed < total) {
    elements.progressCaption.textContent = "已经有进度了，继续往 2D 索引和 grid-stride loop 推进。";
  } else {
    elements.progressCaption.textContent = "当前题单已全部通过，可以继续扩展到 shared memory 和更真实的 CUDA 模式。";
  }
}

function renderExerciseList() {
  elements.list.innerHTML = "";
  state.exercises.forEach((exercise, index) => {
    const button = document.createElement("button");
    const passed = Boolean(state.passedMap[exercise.id]);
    button.className = `exercise-card ${exercise.id === state.activeId ? "active" : ""}`;
    button.innerHTML = `
      <p class="eyebrow">Lesson ${index + 1}</p>
      <h3>${exercise.title}</h3>
      <p>${exercise.summary}</p>
      <div class="exercise-meta">
        <span class="status-pill ${passed ? "done" : "todo"}">${passed ? "已通过" : "待完成"}</span>
        <span class="subtle">${exercise.difficulty}</span>
      </div>
    `;
    button.addEventListener("click", () => loadExercise(exercise.id));
    elements.list.appendChild(button);
  });
  updateProgress();
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function highlightCode(code) {
  const pattern =
    /\/\/.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|^\s*#\s*[a-zA-Z_]\w*.*$|\b(__global__|__device__|__host__|__shared__|__syncthreads|constexpr|const|return|if|else|for|while|break|continue|throw|try|catch|class|struct|namespace|template|typename|using|inline|static|void|extern)\b|\b(dim3|int|float|double|bool|char|long|short|size_t|std::vector|std::ostringstream|std::runtime_error|cudaError_t|cudaEvent_t|BenchmarkResult)\b|\b(blockIdx|threadIdx|blockDim|gridDim|cuda_sim|cudaMalloc|cudaMemcpy|cudaFree|cudaDeviceSynchronize|cudaGetLastError|cudaGetErrorString|cudaMemcpyHostToDevice|cudaMemcpyDeviceToHost|cudaSuccess|atomicAdd|__shfl_down_sync|cudaEventCreate|cudaEventRecord|cudaEventSynchronize|cudaEventElapsedTime|cudaEventDestroy|warpSize)\b|\b\d+(?:\.\d+)?f?\b/gm;

  let result = "";
  let lastIndex = 0;

  for (const match of code.matchAll(pattern)) {
    const token = match[0];
    const index = match.index !== undefined ? match.index : 0;
    result += escapeHtml(code.slice(lastIndex, index));

    let className = "";
    if (token.startsWith("//")) {
      className = "tok-comment";
    } else if (token.startsWith('"') || token.startsWith("'")) {
      className = "tok-string";
    } else if (/^\s*#/.test(token)) {
      className = "tok-preproc";
    } else if (/^\d/.test(token)) {
      className = "tok-number";
    } else if (["blockIdx", "threadIdx", "blockDim", "gridDim", "cuda_sim", "cudaMalloc", "cudaMemcpy", "cudaFree", "cudaDeviceSynchronize", "cudaGetLastError", "cudaGetErrorString", "cudaMemcpyHostToDevice", "cudaMemcpyDeviceToHost", "cudaSuccess", "atomicAdd", "__shfl_down_sync", "cudaEventCreate", "cudaEventRecord", "cudaEventSynchronize", "cudaEventElapsedTime", "cudaEventDestroy", "warpSize"].includes(token)) {
      className = "tok-qualifier";
    } else if (
      ["dim3", "int", "float", "double", "bool", "char", "long", "short", "size_t", "std::vector", "std::ostringstream", "std::runtime_error", "cudaError_t", "cudaEvent_t", "BenchmarkResult"].includes(token)
    ) {
      className = "tok-type";
    } else {
      className = "tok-keyword";
    }

    result += `<span class="${className}">${escapeHtml(token)}</span>`;
    lastIndex = index + token.length;
  }

  result += escapeHtml(code.slice(lastIndex));
  return result || " ";
}

function renderEditorHighlight() {
  const code = elements.editor.value.endsWith("\n") ? `${elements.editor.value} ` : elements.editor.value;
  elements.highlightLayer.innerHTML = highlightCode(code);
}

function renderSolutionHighlight(code) {
  return highlightCode(code);
}

function syncEditorScroll() {
  elements.highlightLayer.scrollTop = elements.editor.scrollTop;
  elements.highlightLayer.scrollLeft = elements.editor.scrollLeft;
}

function insertAtSelection(text) {
  const { selectionStart, selectionEnd, value } = elements.editor;
  elements.editor.value = `${value.slice(0, selectionStart)}${text}${value.slice(selectionEnd)}`;
  const nextPosition = selectionStart + text.length;
  elements.editor.selectionStart = nextPosition;
  elements.editor.selectionEnd = nextPosition;
  state.dirty = true;
  setSaveStatus("编辑中");
  renderEditorHighlight();
}

function hideSolution() {
  elements.solutionBox.classList.add("hidden");
  elements.solutionBox.textContent = "这里会显示参考答案。";
  elements.solutionStatus.textContent = "点击按钮后显示";
}

function hideDiagnosis() {
  elements.diagnosisPanel.classList.add("hidden");
  elements.diagnosisBox.textContent = "";
}

function hideBenchmark() {
  elements.benchmarkPanel.classList.add("hidden");
  elements.benchmarkNaive.textContent = "-";
  elements.benchmarkOptimized.textContent = "-";
  elements.benchmarkSpeedup.textContent = "-";
  elements.benchmarkCaption.textContent = "";
}

function renderBenchmark(outputText) {
  const matches = [...outputText.matchAll(/BENCHMARK\s+naive_ms=([0-9.eE+-]+)\s+optimized_ms=([0-9.eE+-]+)\s+speedup=([0-9.eE+-]+)/g)];
  if (matches.length === 0) {
    hideBenchmark();
    return;
  }

  const match = matches[matches.length - 1];
  const naiveMs = Number.parseFloat(match[1]);
  const optimizedMs = Number.parseFloat(match[2]);
  const speedup = Number.parseFloat(match[3]);

  elements.benchmarkPanel.classList.remove("hidden");
  elements.benchmarkNaive.textContent = `${naiveMs.toFixed(3)} ms`;
  elements.benchmarkOptimized.textContent = `${optimizedMs.toFixed(3)} ms`;
  elements.benchmarkSpeedup.textContent = `${speedup.toFixed(2)}x`;
  if (speedup >= 1.0) {
    elements.benchmarkCaption.textContent = "optimized kernel 比 naive kernel 更快。";
  } else {
    elements.benchmarkCaption.textContent = "这次实验里 optimized kernel 没有跑得更快，值得继续观察配置和数据规模。";
  }
}

function renderDiagram(diagram) {
  if (!diagram) {
    elements.diagramPanel.className = "diagram-panel empty";
    elements.diagramPanel.textContent = "这题暂时没有图解。";
    return;
  }

  elements.diagramPanel.className = "diagram-panel";
  const lanesHtml = diagram.lanes
    .map((lane) => {
      const itemsHtml = lane.items
        .map(
          (item) => `
            <div class="diagram-item">
              <strong>${escapeHtml(item.label)}</strong>
              <span>${escapeHtml(item.note)}</span>
            </div>
          `,
        )
        .join("");
      return `
        <section class="diagram-lane">
          <h4>${escapeHtml(lane.label)}</h4>
          <div class="diagram-items">${itemsHtml}</div>
        </section>
      `;
    })
    .join("");

  elements.diagramPanel.innerHTML = `
    <p class="diagram-title">${escapeHtml(diagram.title)}</p>
    <p class="diagram-intro">${escapeHtml(diagram.intro)}</p>
    <div class="diagram-lanes">${lanesHtml}</div>
    <p class="diagram-footer">${escapeHtml(diagram.footer)}</p>
  `;
}

function resetProgressWithConfirmation() {
  const confirmed = window.confirm("这会清空当前浏览器里的学习进度记录。确定要重置吗？");
  if (!confirmed) {
    return;
  }

  clearPassedMap();
  renderExerciseList();
  updateProgress();
}

function renderExercise(exercise) {
  elements.title.textContent = exercise.title;
  elements.summary.textContent = exercise.summary;
  elements.difficulty.textContent = exercise.difficulty;
  if (exercise.runtime && exercise.runtime.mode === "cuda") {
    elements.runtimeNote.textContent = `当前环境正在使用真实 CUDA 运行。编译器：${exercise.runtime.compiler}`;
  } else {
    elements.runtimeNote.textContent = "当前环境没有检测到 nvcc，所以会自动回退到本地模拟器模式。";
  }
  renderDiagram(exercise.diagram);
  elements.lesson.innerHTML = exercise.lesson_html;
  elements.task.innerHTML = exercise.task_html;
  elements.editor.value = exercise.code;
  renderEditorHighlight();
  syncEditorScroll();

  elements.concepts.innerHTML = "";
  exercise.concepts.forEach((concept) => {
    const tag = document.createElement("span");
    tag.textContent = concept;
    elements.concepts.appendChild(tag);
  });

  elements.hints.innerHTML = "";
  exercise.hints.forEach((hint) => {
    const item = document.createElement("li");
    item.textContent = hint;
    elements.hints.appendChild(item);
  });

  hideSolution();
  hideDiagnosis();
  hideBenchmark();
  state.dirty = false;
  setSaveStatus("已加载");
  setResult("neutral", "等待运行");
  elements.output.textContent = "这里会显示编译错误或 testcase 结果。";
}

async function loadCourse() {
  const data = await fetchJson("/api/course");
  state.exercises = data.exercises;
  state.activeId = state.exercises.length > 0 ? state.exercises[0].id : null;
  renderExerciseList();
  if (state.activeId) {
    await loadExercise(state.activeId);
  }
}

async function loadExercise(exerciseId) {
  if (!exerciseId) {
    return;
  }

  if (state.dirty && state.activeId) {
    await saveCurrentCode();
  }

  const exercise = await fetchJson(`/api/exercise/${exerciseId}`);
  state.activeId = exerciseId;
  renderExerciseList();
  renderExercise(exercise);
}

async function saveCurrentCode() {
  if (!state.activeId) {
    return;
  }

  await fetchJson("/api/save", {
    method: "POST",
    body: JSON.stringify({
      id: state.activeId,
      code: elements.editor.value,
    }),
  });
  state.dirty = false;
  setSaveStatus("已保存");
}

async function resetCurrentCode() {
  if (!state.activeId) {
    return;
  }

  const data = await fetchJson("/api/reset", {
    method: "POST",
    body: JSON.stringify({ id: state.activeId }),
  });
  elements.editor.value = data.code;
  renderEditorHighlight();
  state.dirty = false;
  setSaveStatus("已重置");
  setResult("neutral", "等待运行");
  elements.output.textContent = "starter code 已恢复。";
  hideSolution();
}

async function showSolution() {
  if (!state.activeId) {
    return;
  }

  elements.solutionStatus.textContent = "加载中";
  const data = await fetchJson(`/api/solution/${state.activeId}`);
  elements.solutionBox.classList.remove("hidden");
  elements.solutionBox.innerHTML = renderSolutionHighlight(data.solution_code);
  elements.solutionStatus.textContent = "参考答案已显示";
}

async function runCurrentCode() {
  if (!state.activeId) {
    return;
  }

  setResult("neutral", "运行中");
  elements.output.textContent = "正在编译并运行 testcase，请稍等...";
  setSaveStatus("已自动保存");

  const result = await fetchJson("/api/run", {
    method: "POST",
    body: JSON.stringify({
      id: state.activeId,
      code: elements.editor.value,
    }),
  });

  state.dirty = false;
  if (result.ok) {
    setResult("success", "通过");
    state.passedMap[state.activeId] = true;
    savePassedMap();
    renderExerciseList();
    hideDiagnosis();
    renderBenchmark(result.output);
  } else if (result.stage === "compile") {
    setResult("error", "编译错误");
    hideBenchmark();
    if (result.diagnosis) {
      elements.diagnosisPanel.classList.remove("hidden");
      elements.diagnosisBox.textContent = result.diagnosis;
    } else {
      hideDiagnosis();
    }
  } else {
    setResult("error", "测试失败");
    hideDiagnosis();
    hideBenchmark();
  }

  elements.output.textContent = result.output;
}

elements.editor.addEventListener("input", () => {
  state.dirty = true;
  setSaveStatus("编辑中");
  renderEditorHighlight();
});

elements.editor.addEventListener("scroll", syncEditorScroll);

elements.editor.addEventListener("keydown", (event) => {
  if (event.key === "Tab") {
    event.preventDefault();
    insertAtSelection("    ");
  }
});

elements.saveButton.addEventListener("click", async () => {
  try {
    await saveCurrentCode();
  } catch (error) {
    setResult("error", "保存失败");
    elements.output.textContent = error.message;
  }
});

elements.resetButton.addEventListener("click", async () => {
  try {
    await resetCurrentCode();
  } catch (error) {
    setResult("error", "重置失败");
    elements.output.textContent = error.message;
  }
});

elements.resetProgressButton.addEventListener("click", () => {
  resetProgressWithConfirmation();
});

elements.solutionButton.addEventListener("click", async () => {
  try {
    await showSolution();
  } catch (error) {
    setResult("error", "加载答案失败");
    elements.output.textContent = error.message;
  }
});

elements.runButton.addEventListener("click", async () => {
  try {
    await runCurrentCode();
  } catch (error) {
    setResult("error", "运行失败");
    elements.output.textContent = error.message;
  }
});

window.addEventListener("beforeunload", (event) => {
  if (state.dirty) {
    event.preventDefault();
    event.returnValue = "";
  }
});

loadCourse().catch((error) => {
  setResult("error", "加载失败");
  elements.output.textContent = error.message;
});
