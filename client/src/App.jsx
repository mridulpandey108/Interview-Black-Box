import { useState, useEffect, useRef } from "react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import HumanInterviewRoom from "./HumanInterviewRoom";
const API_URL = import.meta.env.VITE_API_URL || (import.meta.env.PROD ? window.location.origin : "http://localhost:5000");
const DEFAULT_SUBJECTS = [
  "Data Structures & Algorithms",
  "JavaScript",
  "React & Frontend",
  "Node.js & Backend",
  "Database Management Systems (DBMS)",
  "Operating Systems",
  "Computer Networks",
  "Object-Oriented Programming (OOP)",
  "Python",
  "C++",
];

export default function App() {
  // Top-level 2 tabs: "practice" | "assessment"
  const [mainSection, setMainSection] = useState("practice");

  // Sub-modes inside Practice: "mcq-code" | "ai-interview" | "human-interview"
  const [practiceSubMode, setPracticeSubMode] = useState("mcq-code");

  // Sub-modes inside Assessment: "mcq-code" | "ai-interview" | "human-interview" | "results"
  const [assessmentSubMode, setAssessmentSubMode] = useState("mcq-code");

  const [subjects, setSubjects] = useState(DEFAULT_SUBJECTS);
  const [selectedSubject, setSelectedSubject] = useState(DEFAULT_SUBJECTS[0]);
  const [error, setError] = useState("");

  // Practice & AI Interview States
  const [practiceType, setPracticeType] = useState("mcq");
  const [sourceMode, setSourceMode] = useState("curated");
  const [currentQ, setCurrentQ] = useState(null);
  const [answer, setAnswer] = useState("");
  const [evaluation, setEvaluation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [evaluating, setEvaluating] = useState(false);

  // Formal Assessment States (MCQ & Coding saved to MongoDB)
  const [candidateName, setCandidateName] = useState("");
  const [testLevel, setTestLevel] = useState("Combined");
  const [questionCount, setQuestionCount] = useState(10);
  const [includeCodeInTest, setIncludeCodeInTest] = useState(true);
  const [testQuestions, setTestQuestions] = useState([]);
  const [testAnswers, setTestAnswers] = useState({});
  const [currentIdx, setCurrentIdx] = useState(0);
  const [testActive, setTestActive] = useState(false);
  const [testReport, setTestReport] = useState(null);
  const [submittingTest, setSubmittingTest] = useState(false);

  // Saved MongoDB Results History
  const [savedResults, setSavedResults] = useState([]);
  const [searchName, setSearchName] = useState("");
  const [selectedHistoryReport, setSelectedHistoryReport] = useState(null);

  // AI Voice & Mic States
  const [aiSpeaking, setAiSpeaking] = useState(false);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const [showTranscript, setShowTranscript] = useState(true);
  const [isRecording, setIsRecording] = useState(false);
  const [secondsElapsed, setSecondsElapsed] = useState(0);
  const recognitionRef = useRef(null);
  const timerRef = useRef(null);

  // Webcam & MediaPipe States
  const [cameraOn, setCameraOn] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);
  const [visionMetrics, setVisionMetrics] = useState({
    eyeContact: 0,
    attention: 0,
    confidence: 0,
    faceDetected: false,
  });
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const landmarkerRef = useRef(null);
  const animFrameRef = useRef(null);
  const statsRef = useRef({ totalFrames: 0, focusedFrames: 0, eyeFrames: 0 });

  useEffect(() => {
    fetch(`${API_URL}/api/subjects`)
      .then((res) => res.json())
      .then((data) => {
        if (data.subjects?.length > 0) setSubjects(data.subjects);
      })
      .catch(() => {});

    return () => {
      window.speechSynthesis.cancel();
      clearInterval(timerRef.current);
      if (recognitionRef.current) recognitionRef.current.stop();
      stopCamera();
    };
  }, []);

  useEffect(() => {
    if (cameraOn && streamRef.current && videoRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [mainSection, practiceSubMode, assessmentSubMode, cameraOn, testActive]);

  const resetMediaAndErrors = () => {
    window.speechSynthesis.cancel();
    setAiSpeaking(false);
    stopRecording();
    setError("");
    setCurrentQ(null);
    setAnswer("");
    setEvaluation(null);
  };

  const handleMainSectionChange = (section) => {
    resetMediaAndErrors();
    setMainSection(section);
  };

  // --- CAMERA & MEDIAPIPE ---
  const startCamera = async () => {
    if (cameraOn) return;
    setCameraLoading(true);
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      if (!landmarkerRef.current) {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        landmarkerRef.current = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          numFaces: 1,
        });
      }
      statsRef.current = { totalFrames: 0, focusedFrames: 0, eyeFrames: 0 };
      setCameraOn(true);
      detectLoop();
    } catch (err) {
      setError(`Camera error: ${err.message}`);
    } finally {
      setCameraLoading(false);
    }
  };

  const stopCamera = () => {
    cancelAnimationFrame(animFrameRef.current);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
  };

  const detectLoop = () => {
    const video = videoRef.current;
    const landmarker = landmarkerRef.current;
    if (video && landmarker && video.readyState >= 2) {
      const results = landmarker.detectForVideo(video, performance.now());
      statsRef.current.totalFrames += 1;
      if (results.faceLandmarks && results.faceLandmarks.length > 0) {
        const lm = results.faceLandmarks[0];
        const noseX = lm[1].x;
        const faceCenterX = (lm[234].x + lm[454].x) / 2;
        const faceWidth = Math.abs(lm[454].x - lm[234].x) || 0.01;
        const offset = Math.abs(noseX - faceCenterX) / faceWidth;

        if (offset < 0.18) statsRef.current.focusedFrames += 1;
        if (offset < 0.12) statsRef.current.eyeFrames += 1;

        const { totalFrames, focusedFrames, eyeFrames } = statsRef.current;
        const attention = Math.round((focusedFrames / totalFrames) * 100);
        const eyeContact = Math.round((eyeFrames / totalFrames) * 100);
        setVisionMetrics({
          faceDetected: true,
          attention,
          eyeContact,
          confidence: Math.round((attention + eyeContact) / 2),
        });
      } else {
        setVisionMetrics((prev) => ({ ...prev, faceDetected: false }));
      }
    }
    animFrameRef.current = requestAnimationFrame(detectLoop);
  };

  // --- AI VOICE & MIC ---
  const speakQuestion = (text, autoStartMicAfter = false) => {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "en-US";
    utterance.rate = 0.98;
    utterance.onstart = () => setAiSpeaking(true);
    utterance.onend = () => {
      setAiSpeaking(false);
      if (autoStartMicAfter) startRecording();
    };
    utterance.onerror = () => setAiSpeaking(false);
    window.speechSynthesis.speak(utterance);
  };

  const startRecording = () => {
    if (isRecording) return;
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setError("Speech recognition is not supported in this browser. Use Chrome or Edge.");
      return;
    }
    window.speechSynthesis.cancel();
    setAiSpeaking(false);
    const recognition = new SpeechRecognition();
    recognition.lang = "en-US";
    recognition.continuous = true;
    recognition.interimResults = true;
    let finalTranscript = answer ? answer + " " : "";

    recognition.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const piece = event.results[i][0].transcript;
        if (event.results[i].isFinal) finalTranscript += piece + " ";
        else interim += piece;
      }
      setAnswer(finalTranscript + interim);
    };
    recognition.onerror = () => stopRecording();
    recognition.start();
    recognitionRef.current = recognition;
    setIsRecording(true);
    timerRef.current = setInterval(() => setSecondsElapsed((p) => p + 1), 1000);
  };

  const stopRecording = () => {
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }
    clearInterval(timerRef.current);
    setIsRecording(false);
  };

  // --- FETCH QUESTION & EVALUATE (Practice + AI Interview) ---
  const handleGetQuestion = async (qType, requireName = false) => {
    if (requireName && !candidateName.trim()) {
      setError("Please enter Candidate Name first.");
      return;
    }
    window.speechSynthesis.cancel();
    stopRecording();
    setLoading(true);
    setError("");
    setCurrentQ(null);
    setAnswer("");
    setEvaluation(null);
    setSecondsElapsed(0);
    statsRef.current = { totalFrames: 0, focusedFrames: 0, eyeFrames: 0 };

    try {
      const res = await fetch(`${API_URL}/api/questions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ subject: selectedSubject, questionType: qType, mode: sourceMode }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to load question.");
      setCurrentQ(data);

      // Activate BOTH camera & microphone for AI Video Interview
      if (qType === "conceptual") {
        if (!cameraOn) await startCamera();
        if (autoSpeak) speakQuestion(data.question, true);
        else startRecording();
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleEvaluateSingle = async () => {
    window.speechSynthesis.cancel();
    stopRecording();
    if (!answer.trim() || !currentQ) return;
    setEvaluating(true);
    setError("");
    setEvaluation(null);

    try {
      const res = await fetch(`${API_URL}/api/evaluate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          subject: currentQ.subject,
          type: currentQ.type,
          question: currentQ.question,
          answer,
          correctOption: currentQ.correctOption,
          referenceAnswer: currentQ.referenceAnswer,
          durationSeconds: secondsElapsed,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Evaluation failed.");
      setEvaluation({ ...data, visionSnapshot: cameraOn ? { ...visionMetrics } : null });

      if (currentQ.type === "conceptual" && autoSpeak) {
        speakQuestion(`You scored ${data.score} out of 10. ${data.strengths}`, false);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setEvaluating(false);
    }
  };

  // --- FORMAL ASSESSMENT TEST (Saved to MongoDB) ---
  const handleStartAssessment = async () => {
    if (!candidateName.trim()) {
      setError("Please enter Candidate Name before starting the assessment.");
      return;
    }
    setLoading(true);
    setError("");
    setTestReport(null);
    setTestAnswers({});
    setCurrentIdx(0);

    try {
      const res = await fetch(`${API_URL}/api/test/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          subject: selectedSubject,
          level: testLevel,
          count: questionCount,
          includeCode: includeCodeInTest,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not start test.");
      setTestQuestions(data.questions);
      setTestActive(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmitAssessment = async () => {
    setSubmittingTest(true);
    setError("");
    try {
      const responses = testQuestions.map((q) => ({
        questionId: q.id,
        userAnswer: testAnswers[q.id] || "",
      }));

      const res = await fetch(`${API_URL}/api/test/submit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidateName,
          subject: selectedSubject,
          level: testLevel,
          responses,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to submit test.");
      setTestReport(data.report);
      setTestActive(false);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmittingTest(false);
    }
  };

  const fetchSavedResults = async (nameQuery = searchName) => {
    try {
      const url = nameQuery
        ? `${API_URL}/api/results?name=${encodeURIComponent(nameQuery)}`
        : `${API_URL}/api/results`;
      const res = await fetch(url);
      const data = await res.json();
      if (res.ok) setSavedResults(data.results || []);
    } catch {
      setError("Failed to load saved test results from MongoDB.");
    }
  };

  // --- REUSABLE UI BLOCKS ---
  const renderOptionalCameraBar = () => (
    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", background: "#1e293b", color: "#fff", padding: "12px 18px", borderRadius: "10px", marginBottom: "18px", flexWrap: "wrap", gap: "12px" }}>
      <div style={{ display: "flex", alignItems: "center", gap: "14px" }}>
        <div style={{ position: "relative", width: "145px", height: "98px", background: "#020617", borderRadius: "8px", overflow: "hidden", border: cameraOn ? (visionMetrics.faceDetected ? "2px solid #22c55e" : "2px solid #eab308") : "1px solid #334155" }}>
          <video
            ref={videoRef}
            muted
            playsInline
            style={{ width: "100%", height: "100%", objectFit: "cover", transform: "scaleX(-1)", display: cameraOn ? "block" : "none" }}
          />
          {cameraOn ? (
            <span style={{ position: "absolute", top: "6px", left: "6px", background: "#dc2626", color: "#fff", fontSize: "10px", fontWeight: "bold", padding: "2px 6px", borderRadius: "4px" }}>LIVE</span>
          ) : (
            <div style={{ width: "100%", height: "100%", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "12px", color: "#94a3b8" }}>Camera Off</div>
          )}
        </div>
        <div>
          <div style={{ fontWeight: "bold", fontSize: "14px" }}>Candidate Webcam (Optional Proctoring)</div>
          <div style={{ fontSize: "12px", color: "#cbd5e1", marginTop: "3px" }}>
            {cameraOn
              ? `Active • Eye Contact: ${visionMetrics.eyeContact}% | Focus: ${visionMetrics.attention}%`
              : "Turn ON camera to preview yourself during MCQ & Coding."}
          </div>
        </div>
      </div>

      {!cameraOn ? (
        <button type="button" onClick={startCamera} disabled={cameraLoading} style={{ padding: "8px 14px", fontSize: "13px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontWeight: "bold" }}>
          {cameraLoading ? "Starting..." : "Turn Camera ON"}
        </button>
      ) : (
        <button type="button" onClick={stopCamera} style={{ padding: "8px 14px", fontSize: "13px", background: "#dc2626", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontWeight: "bold" }}>
          Turn Camera OFF
        </button>
      )}
    </div>
  );

  const renderAIVideoInterviewStage = (isAssessment = false) => (
    <div>
      {isAssessment && (
        <div style={{ maxWidth: "460px", margin: "0 auto 16px auto" }}>
          <input
            value={candidateName}
            onChange={(e) => setCandidateName(e.target.value)}
            placeholder="Enter Candidate Name *"
            style={{ width: "100%", padding: "10px", fontSize: "15px", boxSizing: "border-box" }}
          />
        </div>
      )}

      <div style={{ display: "flex", flexWrap: "wrap", gap: "10px", marginBottom: "18px", justifyContent: "center" }}>
        <select value={selectedSubject} onChange={(e) => setSelectedSubject(e.target.value)} style={{ flex: 2, minWidth: "200px", padding: "10px" }}>
          {subjects.map((sub) => <option key={sub} value={sub}>{sub}</option>)}
        </select>
        <select value={sourceMode} onChange={(e) => setSourceMode(e.target.value)} style={{ flex: 1, minWidth: "135px", padding: "10px" }}>
          <option value="curated">Curated Bank</option>
          <option value="ai">AI Generated</option>
        </select>
        <button
          onClick={() => handleGetQuestion("conceptual", isAssessment)}
          disabled={loading}
          style={{ padding: "10px 20px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "6px", fontWeight: "bold", cursor: "pointer" }}
        >
          {loading ? "Connecting..." : "Next Interview Question"}
        </button>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "16px", background: "#0f172a", padding: "18px", borderRadius: "12px", marginBottom: "20px", color: "#fff" }}>
        <div style={{ background: "#1e293b", borderRadius: "10px", padding: "16px", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", minHeight: "195px", border: aiSpeaking ? "2px solid #38bdf8" : "2px solid #334155" }}>
          <div style={{ width: "76px", height: "76px", borderRadius: "50%", background: aiSpeaking ? "#0284c7" : "#334155", display: "flex", alignItems: "center", justifyContent: "center", fontSize: "26px", fontWeight: "bold", boxShadow: aiSpeaking ? "0 0 0 10px rgba(56, 189, 248, 0.25)" : "none", marginBottom: "10px" }}>
            AI
          </div>
          <div style={{ fontWeight: "bold" }}>AI Technical Interviewer</div>
          <div style={{ fontSize: "13px", color: aiSpeaking ? "#38bdf8" : "#94a3b8", marginTop: "4px" }}>
            {aiSpeaking ? "Speaking question..." : isRecording ? "Listening to you..." : "Ready"}
          </div>
          <div style={{ display: "flex", gap: "8px", marginTop: "12px" }}>
            {currentQ && (
              <button type="button" onClick={() => speakQuestion(currentQ.question, false)} style={{ padding: "5px 10px", fontSize: "12px", background: "#334155", color: "#fff", border: "none", borderRadius: "4px", cursor: "pointer" }}>
                Replay Voice
              </button>
            )}
            <button type="button" onClick={() => { if (autoSpeak) window.speechSynthesis.cancel(); setAutoSpeak((p) => !p); }} style={{ padding: "5px 10px", fontSize: "12px", background: autoSpeak ? "#15803d" : "#475569", color: "#fff", border: "none", borderRadius: "4px", cursor: "pointer" }}>
              AI Voice: {autoSpeak ? "ON" : "OFF"}
            </button>
          </div>
        </div>

        <div style={{ background: "#1e293b", borderRadius: "10px", padding: "16px", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "space-between", minHeight: "195px", border: isRecording ? "2px solid #ef4444" : "2px solid #334155" }}>
          <div style={{ width: "100%", display: "flex", justifyContent: "center", position: "relative" }}>
            <video ref={videoRef} muted playsInline style={{ width: "220px", height: "135px", background: "#020617", borderRadius: "8px", objectFit: "cover", transform: "scaleX(-1)", border: cameraOn ? (visionMetrics.faceDetected ? "2px solid #22c55e" : "2px solid #eab308") : "1px solid #334155" }} />
            {!cameraOn && <span style={{ position: "absolute", top: "55px", fontSize: "13px", color: "#94a3b8" }}>Camera Off</span>}
          </div>

          {cameraOn && (
            <div style={{ display: "flex", gap: "14px", fontSize: "12px", marginTop: "8px" }}>
              <span style={{ color: "#38bdf8" }}>Eye: <strong>{visionMetrics.eyeContact}%</strong></span>
              <span style={{ color: "#4ade80" }}>Focus: <strong>{visionMetrics.attention}%</strong></span>
              <span style={{ color: "#facc15" }}>Confidence: <strong>{visionMetrics.confidence}%</strong></span>
            </div>
          )}

          <div style={{ display: "flex", gap: "10px", marginTop: "10px" }}>
            {!cameraOn ? (
              <button type="button" onClick={startCamera} disabled={cameraLoading} style={{ padding: "6px 12px", fontSize: "13px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "5px", cursor: "pointer" }}>
                Camera ON
              </button>
            ) : (
              <button type="button" onClick={stopCamera} style={{ padding: "6px 12px", fontSize: "13px", background: "#475569", color: "#fff", border: "none", borderRadius: "5px", cursor: "pointer" }}>
                Camera OFF
              </button>
            )}

            {!isRecording ? (
              <button type="button" onClick={startRecording} style={{ padding: "6px 12px", fontSize: "13px", background: "#16a34a", color: "#fff", border: "none", borderRadius: "5px", cursor: "pointer", fontWeight: "bold" }}>
                Unmute / Speak ({secondsElapsed}s)
              </button>
            ) : (
              <button type="button" onClick={stopRecording} style={{ padding: "6px 12px", fontSize: "13px", background: "#dc2626", color: "#fff", border: "none", borderRadius: "5px", cursor: "pointer", fontWeight: "bold" }}>
                Mute / Done ({secondsElapsed}s)
              </button>
            )}
          </div>
        </div>
      </div>

      {currentQ && currentQ.type === "conceptual" && (
        <div style={{ background: "#f8f9fa", border: "1px solid #ddd", padding: "20px", borderRadius: "8px", marginBottom: "20px" }}>
          <p style={{ fontSize: "17px", lineHeight: "1.5", marginTop: 0 }}>{currentQ.question}</p>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
            <span style={{ fontSize: "13px", color: "#475569" }}>{isRecording ? "Mic & Camera active — speak naturally." : "Click 'Unmute / Speak' or edit response below."}</span>
            <button type="button" onClick={() => setShowTranscript((p) => !p)} style={{ fontSize: "12px", padding: "4px 8px", cursor: "pointer" }}>
              {showTranscript ? "Hide Live Captions" : "Show Live Captions"}
            </button>
          </div>
          {showTranscript && (
            <textarea rows="4" value={answer} onChange={(e) => setAnswer(e.target.value)} placeholder="Live speech captions appear here..." style={{ width: "100%", padding: "12px", fontSize: "15px", boxSizing: "border-box" }} />
          )}
          <button onClick={handleEvaluateSingle} disabled={evaluating || !answer.trim()} style={{ marginTop: "14px", padding: "10px 24px", fontWeight: "bold", cursor: "pointer" }}>
            {evaluating ? "Evaluating..." : "Submit Answer"}
          </button>
        </div>
      )}

      {evaluation && (
        <div style={{ border: "2px solid #16a34a", background: "#f0fdf4", padding: "20px", borderRadius: "8px" }}>
          <h2 style={{ marginTop: 0 }}>Score: {evaluation.score} / 10</h2>
          <p><strong>Feedback:</strong> {evaluation.strengths}</p>
          <p><strong>Improvement:</strong> {evaluation.improvements}</p>
          {evaluation.speechMetrics && evaluation.speechMetrics.durationSeconds > 0 && (
            <p><strong>Speech:</strong> {evaluation.speechMetrics.wpm} WPM ({evaluation.speechMetrics.paceStatus}) • Fillers: {evaluation.speechMetrics.fillerCount}</p>
          )}
          {evaluation.visionSnapshot && (
            <p><strong>Vision:</strong> Eye Contact {evaluation.visionSnapshot.eyeContact}% • Attention {evaluation.visionSnapshot.attention}% • Confidence {evaluation.visionSnapshot.confidence}%</p>
          )}
        </div>
      )}
    </div>
  );

  return (
    <div style={{ maxWidth: "950px", margin: "24px auto", fontFamily: "sans-serif", padding: "0 20px" }}>
      <h1 style={{ textAlign: "center", lineHeight: "1.3", marginBottom: "18px" }}>Interview Black Box</h1>

      {/* ONLY 2 MAIN SECTIONS: 1. PRACTICE | 2. ASSESSMENT */}
      <div style={{ display: "flex", justifyContent: "center", gap: "14px", marginBottom: "20px" }}>
        <button
          onClick={() => handleMainSectionChange("practice")}
          style={{
            padding: "12px 32px",
            fontSize: "16px",
            fontWeight: "bold",
            borderRadius: "8px",
            border: mainSection === "practice" ? "2px solid #2563eb" : "1px solid #cbd5e1",
            background: mainSection === "practice" ? "#2563eb" : "#f8fafc",
            color: mainSection === "practice" ? "#fff" : "#1e293b",
            cursor: "pointer",
          }}
        >
          1. Practice
        </button>

        <button
          onClick={() => handleMainSectionChange("assessment")}
          style={{
            padding: "12px 32px",
            fontSize: "16px",
            fontWeight: "bold",
            borderRadius: "8px",
            border: mainSection === "assessment" ? "2px solid #16a34a" : "1px solid #cbd5e1",
            background: mainSection === "assessment" ? "#16a34a" : "#f8fafc",
            color: mainSection === "assessment" ? "#fff" : "#1e293b",
            cursor: "pointer",
          }}
        >
          2. Assessment
        </button>
      </div>

      {error && <p style={{ color: "#dc2626", textAlign: "center", fontWeight: "500" }}>{error}</p>}

      {/* ==================== SECTION 1: PRACTICE ==================== */}
      {mainSection === "practice" && (
        <div>
          {/* Practice Sub-Navigation */}
          <div style={{ display: "flex", justifyContent: "center", gap: "8px", marginBottom: "20px", flexWrap: "wrap", borderBottom: "1px solid #e2e8f0", paddingBottom: "14px" }}>
            {[
              { id: "mcq-code", label: "MCQ & Coding Practice" },
              { id: "ai-interview", label: "AI Technical Interview" },
              { id: "human-interview", label: "1-on-1 Human Interview" },
            ].map((item) => (
              <button
                key={item.id}
                onClick={() => { resetMediaAndErrors(); setPracticeSubMode(item.id); }}
                style={{
                  padding: "8px 16px",
                  fontSize: "14px",
                  fontWeight: "600",
                  borderRadius: "6px",
                  border: "none",
                  background: practiceSubMode === item.id ? "#1e293b" : "#e2e8f0",
                  color: practiceSubMode === item.id ? "#fff" : "#1e293b",
                  cursor: "pointer",
                }}
              >
                {item.label}
              </button>
            ))}
          </div>

          {/* Practice -> MCQ & Coding */}
          {practiceSubMode === "mcq-code" && (
            <div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "10px", marginBottom: "16px", justifyContent: "center" }}>
                <select value={selectedSubject} onChange={(e) => setSelectedSubject(e.target.value)} style={{ flex: 2, minWidth: "200px", padding: "10px" }}>
                  {subjects.map((sub) => <option key={sub} value={sub}>{sub}</option>)}
                </select>
                <select value={practiceType} onChange={(e) => { setPracticeType(e.target.value); setCurrentQ(null); setEvaluation(null); }} style={{ flex: 1, minWidth: "140px", padding: "10px" }}>
                  <option value="mcq">MCQ</option>
                  <option value="code">Code Writing</option>
                </select>
                <select value={sourceMode} onChange={(e) => setSourceMode(e.target.value)} style={{ flex: 1, minWidth: "130px", padding: "10px" }}>
                  <option value="curated">Curated Bank</option>
                  <option value="ai">AI Generated</option>
                </select>
                <button onClick={() => handleGetQuestion(practiceType, false)} disabled={loading} style={{ padding: "10px 20px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "6px", fontWeight: "bold", cursor: "pointer" }}>
                  {loading ? "Loading..." : "Next Question"}
                </button>
              </div>

              {renderOptionalCameraBar()}

              {currentQ && (
                <div style={{ background: "#f8f9fa", border: "1px solid #ddd", padding: "20px", borderRadius: "8px", marginBottom: "20px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "13px", color: "#555", marginBottom: "8px" }}>
                    <strong>{currentQ.subject}</strong>
                    <span>{currentQ.type.toUpperCase()} • {currentQ.difficulty || "Practice"}</span>
                  </div>
                  <p style={{ fontSize: "17px", lineHeight: "1.5" }}>{currentQ.question}</p>

                  {currentQ.type === "mcq" && currentQ.options && (
                    <div style={{ display: "flex", flexDirection: "column", gap: "10px", marginTop: "14px" }}>
                      {currentQ.options.map((opt, idx) => (
                        <label key={idx} style={{ padding: "10px 14px", border: answer === opt ? "2px solid #2563eb" : "1px solid #ccc", borderRadius: "6px", background: answer === opt ? "#eff6ff" : "#fff", cursor: "pointer" }}>
                          <input type="radio" name="practiceOpt" checked={answer === opt} onChange={() => setAnswer(opt)} style={{ marginRight: "10px" }} />
                          {opt}
                        </label>
                      ))}
                    </div>
                  )}

                  {currentQ.type === "code" && (
                    <textarea rows="8" value={answer} onChange={(e) => setAnswer(e.target.value)} placeholder="// Write your code and complexity..." style={{ width: "100%", padding: "12px", fontFamily: "monospace", background: "#1e1e1e", color: "#d4d4d4", borderRadius: "6px", marginTop: "12px", boxSizing: "border-box" }} />
                  )}

                  <button onClick={handleEvaluateSingle} disabled={evaluating || !answer.trim()} style={{ marginTop: "14px", padding: "10px 22px", fontWeight: "bold", cursor: "pointer" }}>
                    {evaluating ? "Checking..." : "Check Answer"}
                  </button>
                </div>
              )}

              {evaluation && (
                <div style={{ border: "2px solid #16a34a", background: "#f0fdf4", padding: "18px", borderRadius: "8px" }}>
                  <h3 style={{ marginTop: 0 }}>Score: {evaluation.score} / 10</h3>
                  <p><strong>Result:</strong> {evaluation.strengths}</p>
                  <p><strong>Explanation:</strong> {evaluation.improvements}</p>
                </div>
              )}
            </div>
          )}

          {/* Practice -> AI Technical Interview */}
          {practiceSubMode === "ai-interview" && renderAIVideoInterviewStage(false)}

          {/* Practice -> 1-on-1 Human Interview */}
          {practiceSubMode === "human-interview" && (
            <HumanInterviewRoom defaultCandidateName={candidateName} isAssessmentMode={false} />
          )}
        </div>
      )}

      {/* ==================== SECTION 2: ASSESSMENT ==================== */}
      {mainSection === "assessment" && (
        <div>
          {/* Assessment Sub-Navigation */}
          <div style={{ display: "flex", justifyContent: "center", gap: "8px", marginBottom: "20px", flexWrap: "wrap", borderBottom: "1px solid #e2e8f0", paddingBottom: "14px" }}>
            {[
              { id: "mcq-code", label: "MCQ & Coding Assessment (Saved)" },
              { id: "ai-interview", label: "AI Technical Interview" },
              { id: "human-interview", label: "1-on-1 Human Interview" },
              { id: "results", label: "Saved Assessment Results" },
            ].map((item) => (
              <button
                key={item.id}
                onClick={() => {
                  resetMediaAndErrors();
                  setAssessmentSubMode(item.id);
                  if (item.id === "results") fetchSavedResults("");
                }}
                style={{
                  padding: "8px 15px",
                  fontSize: "14px",
                  fontWeight: "600",
                  borderRadius: "6px",
                  border: "none",
                  background: assessmentSubMode === item.id ? "#16a34a" : "#e2e8f0",
                  color: assessmentSubMode === item.id ? "#fff" : "#1e293b",
                  cursor: "pointer",
                }}
              >
                {item.label}
              </button>
            ))}
          </div>

          {/* Assessment -> MCQ & Coding (Saved to MongoDB) */}
          {assessmentSubMode === "mcq-code" && (
            <div>
              {!testActive && !testReport && (
                <div style={{ background: "#f8fafc", border: "1px solid #cbd5e1", padding: "24px", borderRadius: "10px", maxWidth: "600px", margin: "0 auto" }}>
                  <h2 style={{ marginTop: 0 }}>Formal MCQ & Coding Assessment</h2>
                  <p style={{ fontSize: "14px", color: "#475569" }}>
                    Answers remain hidden until final submission. Complete scorecards, attempted answers, and actual answers are saved permanently to MongoDB.
                  </p>

                  <div style={{ display: "flex", flexDirection: "column", gap: "14px", marginTop: "16px" }}>
                    <div>
                      <label style={{ display: "block", fontWeight: "bold", marginBottom: "5px" }}>Candidate Full Name *</label>
                      <input
                        value={candidateName}
                        onChange={(e) => setCandidateName(e.target.value)}
                        placeholder="Enter Candidate Name"
                        style={{ width: "100%", padding: "10px", fontSize: "15px", boxSizing: "border-box" }}
                      />
                    </div>

                    <div>
                      <label style={{ display: "block", fontWeight: "bold", marginBottom: "5px" }}>Subject</label>
                      <select value={selectedSubject} onChange={(e) => setSelectedSubject(e.target.value)} style={{ width: "100%", padding: "10px", fontSize: "15px" }}>
                        {subjects.map((sub) => <option key={sub} value={sub}>{sub}</option>)}
                      </select>
                    </div>

                    <div style={{ display: "flex", gap: "12px" }}>
                      <div style={{ flex: 1 }}>
                        <label style={{ display: "block", fontWeight: "bold", marginBottom: "5px" }}>Difficulty Level</label>
                        <select value={testLevel} onChange={(e) => setTestLevel(e.target.value)} style={{ width: "100%", padding: "10px", fontSize: "15px" }}>
                          <option value="Easy">Easy</option>
                          <option value="Medium">Medium</option>
                          <option value="Hard">Hard</option>
                          <option value="Combined">Combined (Easy + Medium + Hard)</option>
                        </select>
                      </div>

                      <div style={{ flex: 1 }}>
                        <label style={{ display: "block", fontWeight: "bold", marginBottom: "5px" }}>Questions</label>
                        <select value={questionCount} onChange={(e) => setQuestionCount(Number(e.target.value))} style={{ width: "100%", padding: "10px", fontSize: "15px" }}>
                          <option value={5}>5 Questions</option>
                          <option value={10}>10 Questions</option>
                          <option value={15}>15 Questions</option>
                          <option value={20}>20 Questions</option>
                        </select>
                      </div>
                    </div>

                    <label style={{ display: "flex", alignItems: "center", gap: "8px", fontSize: "14px", cursor: "pointer" }}>
                      <input type="checkbox" checked={includeCodeInTest} onChange={(e) => setIncludeCodeInTest(e.target.checked)} />
                      Include Code Writing questions along with MCQs
                    </label>

                    <button
                      onClick={handleStartAssessment}
                      disabled={loading}
                      style={{ padding: "12px", background: "#16a34a", color: "#fff", border: "none", borderRadius: "6px", fontSize: "16px", fontWeight: "bold", cursor: "pointer", marginTop: "6px" }}
                    >
                      {loading ? "Preparing Test..." : "Start Assessment Test"}
                    </button>
                  </div>
                </div>
              )}

              {testActive && testQuestions.length > 0 && (
                <div>
                  {renderOptionalCameraBar()}

                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", background: "#e2e8f0", padding: "12px 16px", borderRadius: "8px", marginBottom: "16px" }}>
                    <span><strong>Candidate:</strong> {candidateName} | <strong>{selectedSubject}</strong> ({testLevel})</span>
                    <span><strong>Question {currentIdx + 1} of {testQuestions.length}</strong> (Attempted: {Object.values(testAnswers).filter((v) => v?.trim()).length})</span>
                  </div>

                  <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", marginBottom: "16px" }}>
                    {testQuestions.map((q, idx) => {
                      const answered = Boolean(testAnswers[q.id]?.trim());
                      return (
                        <button
                          key={q.id}
                          onClick={() => setCurrentIdx(idx)}
                          style={{
                            width: "36px",
                            height: "36px",
                            borderRadius: "6px",
                            border: currentIdx === idx ? "2px solid #1e293b" : "1px solid #94a3b8",
                            background: answered ? "#16a34a" : "#fff",
                            color: answered ? "#fff" : "#1e293b",
                            fontWeight: "bold",
                            cursor: "pointer",
                          }}
                        >
                          {idx + 1}
                        </button>
                      );
                    })}
                  </div>

                  {(() => {
                    const q = testQuestions[currentIdx];
                    const savedAns = testAnswers[q.id] || "";
                    return (
                      <div style={{ background: "#f8f9fa", border: "1px solid #cbd5e1", padding: "20px", borderRadius: "8px" }}>
                        <div style={{ fontSize: "13px", color: "#475569", marginBottom: "8px" }}>
                          <strong>Q{currentIdx + 1}.</strong> [{q.difficulty} • {q.type.toUpperCase()}]
                        </div>
                        <p style={{ fontSize: "17px", lineHeight: "1.5" }}>{q.question}</p>

                        {q.type === "mcq" && (
                          <div style={{ display: "flex", flexDirection: "column", gap: "10px", marginTop: "14px" }}>
                            {q.options.map((opt, idx) => (
                              <label key={idx} style={{ padding: "10px 14px", border: savedAns === opt ? "2px solid #2563eb" : "1px solid #ccc", borderRadius: "6px", background: savedAns === opt ? "#eff6ff" : "#fff", cursor: "pointer" }}>
                                <input
                                  type="radio"
                                  name={`testQ_${q.id}`}
                                  checked={savedAns === opt}
                                  onChange={() => setTestAnswers((prev) => ({ ...prev, [q.id]: opt }))}
                                  style={{ marginRight: "10px" }}
                                />
                                {opt}
                              </label>
                            ))}
                          </div>
                        )}

                        {q.type === "code" && (
                          <textarea
                            rows="9"
                            value={savedAns}
                            onChange={(e) => setTestAnswers((prev) => ({ ...prev, [q.id]: e.target.value }))}
                            placeholder="// Write your solution code here..."
                            style={{ width: "100%", padding: "12px", fontFamily: "monospace", background: "#1e1e1e", color: "#d4d4d4", borderRadius: "6px", marginTop: "12px", boxSizing: "border-box" }}
                          />
                        )}

                        <div style={{ display: "flex", justifyContent: "space-between", marginTop: "20px" }}>
                          <button onClick={() => setCurrentIdx((p) => Math.max(0, p - 1))} disabled={currentIdx === 0} style={{ padding: "9px 18px", cursor: "pointer" }}>
                            Previous
                          </button>

                          {currentIdx < testQuestions.length - 1 ? (
                            <button onClick={() => setCurrentIdx((p) => p + 1)} style={{ padding: "9px 18px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontWeight: "bold" }}>
                              Save & Next
                            </button>
                          ) : (
                            <button onClick={handleSubmitAssessment} disabled={submittingTest} style={{ padding: "10px 24px", background: "#16a34a", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontWeight: "bold" }}>
                              {submittingTest ? "Grading & Saving..." : "Submit Final Test"}
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })()}
                </div>
              )}

              {testReport && (
                <div style={{ background: "#fff", border: "2px solid #2563eb", padding: "22px", borderRadius: "10px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", borderBottom: "1px solid #e2e8f0", paddingBottom: "14px" }}>
                    <div>
                      <h2 style={{ margin: 0 }}>Saved to MongoDB — {testReport.candidateName}</h2>
                      <p style={{ margin: "4px 0 0 0", color: "#475569" }}>{testReport.subject} • Level: {testReport.level}</p>
                    </div>
                    <button onClick={() => setTestReport(null)} style={{ padding: "8px 16px", cursor: "pointer" }}>
                      Take Another Test
                    </button>
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: "12px", margin: "18px 0", textAlign: "center" }}>
                    <div style={{ background: "#eff6ff", padding: "12px", borderRadius: "8px" }}>
                      <div style={{ fontSize: "22px", fontWeight: "bold", color: "#1d4ed8" }}>{testReport.totalScore} / {testReport.maxScore}</div>
                      <div style={{ fontSize: "13px" }}>Total Score</div>
                    </div>
                    <div style={{ background: "#f8fafc", padding: "12px", borderRadius: "8px" }}>
                      <div style={{ fontSize: "22px", fontWeight: "bold" }}>{testReport.attemptedCount} / {testReport.totalQuestions}</div>
                      <div style={{ fontSize: "13px" }}>Attempted</div>
                    </div>
                    <div style={{ background: "#f0fdf4", padding: "12px", borderRadius: "8px" }}>
                      <div style={{ fontSize: "22px", fontWeight: "bold", color: "#15803d" }}>{testReport.correctCount}</div>
                      <div style={{ fontSize: "13px" }}>Correct</div>
                    </div>
                    <div style={{ background: "#fef2f2", padding: "12px", borderRadius: "8px" }}>
                      <div style={{ fontSize: "22px", fontWeight: "bold", color: "#dc2626" }}>{testReport.attemptedCount - testReport.correctCount}</div>
                      <div style={{ fontSize: "13px" }}>Wrong</div>
                    </div>
                  </div>

                  <h3>Question-by-Question Review</h3>
                  {testReport.details.map((d, i) => (
                    <div key={i} style={{ borderLeft: d.isCorrect ? "4px solid #16a34a" : "4px solid #dc2626", background: "#f8fafc", padding: "14px", marginBottom: "12px", borderRadius: "6px" }}>
                      <div style={{ fontWeight: "bold" }}>Q{i + 1}. {d.question} ({d.score}/10)</div>
                      <p style={{ margin: "6px 0", color: d.isCorrect ? "#15803d" : "#dc2626" }}>
                        <strong>Your Answer:</strong> {d.userAnswer}
                      </p>
                      <p style={{ margin: "6px 0", color: "#0f172a" }}>
                        <strong>Actual Answer:</strong> {d.actualAnswer}
                      </p>
                      <p style={{ margin: "4px 0 0 0", fontSize: "13px", color: "#475569" }}>
                        <strong>Remark:</strong> {d.feedback}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Assessment -> AI Technical Interview */}
          {assessmentSubMode === "ai-interview" && renderAIVideoInterviewStage(true)}

          {/* Assessment -> 1-on-1 Human Interview */}
          {assessmentSubMode === "human-interview" && (
            <HumanInterviewRoom defaultCandidateName={candidateName} isAssessmentMode={true} />
          )}

          {/* Assessment -> Saved Results History (MongoDB) */}
          {assessmentSubMode === "results" && (
            <div>
              <div style={{ display: "flex", gap: "10px", marginBottom: "18px" }}>
                <input
                  value={searchName}
                  onChange={(e) => setSearchName(e.target.value)}
                  placeholder="Search saved results by Candidate Name..."
                  style={{ flex: 1, padding: "10px", fontSize: "15px" }}
                />
                <button onClick={() => fetchSavedResults(searchName)} style={{ padding: "10px 20px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "6px", fontWeight: "bold", cursor: "pointer" }}>
                  Search
                </button>
              </div>

              {selectedHistoryReport ? (
                <div style={{ border: "1px solid #cbd5e1", padding: "20px", borderRadius: "8px" }}>
                  <button onClick={() => setSelectedHistoryReport(null)} style={{ marginBottom: "14px", padding: "6px 14px", cursor: "pointer" }}>
                    Back to All Results
                  </button>
                  <h2>{selectedHistoryReport.candidateName} — {selectedHistoryReport.subject} ({selectedHistoryReport.level})</h2>
                  <p><strong>Score:</strong> {selectedHistoryReport.totalScore}/{selectedHistoryReport.maxScore} | <strong>Attempted:</strong> {selectedHistoryReport.attemptedCount}/{selectedHistoryReport.totalQuestions} | <strong>Correct:</strong> {selectedHistoryReport.correctCount}</p>

                  {selectedHistoryReport.details.map((d, i) => (
                    <div key={i} style={{ borderLeft: d.isCorrect ? "4px solid #16a34a" : "4px solid #dc2626", background: "#f8fafc", padding: "12px", marginBottom: "10px", borderRadius: "6px" }}>
                      <div><strong>Q{i + 1}. {d.question}</strong></div>
                      <div style={{ marginTop: "4px" }}><strong>Candidate Answer:</strong> {d.userAnswer}</div>
                      <div style={{ marginTop: "4px" }}><strong>Actual Answer:</strong> {d.actualAnswer}</div>
                    </div>
                  ))}
                </div>
              ) : savedResults.length === 0 ? (
                <p style={{ textAlign: "center", color: "#64748b" }}>No saved assessment results found in MongoDB yet.</p>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                  {savedResults.map((r) => (
                    <div key={r._id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "14px 18px", border: "1px solid #cbd5e1", borderRadius: "8px", background: "#f8fafc", flexWrap: "wrap", gap: "10px" }}>
                      <div>
                        <div style={{ fontWeight: "bold", fontSize: "16px" }}>{r.candidateName} — {r.subject} ({r.level})</div>
                        <div style={{ fontSize: "13px", color: "#475569" }}>
                          Score: <strong>{r.totalScore}/{r.maxScore}</strong> • Attempted: {r.attemptedCount}/{r.totalQuestions} • Correct: {r.correctCount} • {new Date(r.submittedAt).toLocaleString()}
                        </div>
                      </div>
                      <button onClick={() => setSelectedHistoryReport(r)} style={{ padding: "8px 14px", background: "#1e293b", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer" }}>
                        View Full Sheet
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
