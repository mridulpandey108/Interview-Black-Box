import { useState, useEffect, useRef } from "react";
import { io } from "socket.io-client";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const ICE_SERVERS = {
  iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
};

export default function HumanInterviewRoom({ defaultCandidateName = "", isAssessmentMode = false }) {
  const [role, setRole] = useState("candidate");
  const [userName, setUserName] = useState(defaultCandidateName);
  const [roomId, setRoomId] = useState("");
  const [inCall, setInCall] = useState(false);
  const [peerStatus, setPeerStatus] = useState("Waiting for other participant to join...");
  const [error, setError] = useState("");
  const [infoNote, setInfoNote] = useState("");

  // Media states
  const [micMuted, setMicMuted] = useState(false);
  const [camOff, setCamOff] = useState(false);

  // Interviewer controls & Live question sync
  const [liveQuestionInput, setLiveQuestionInput] = useState("");
  const [activePrompt, setActivePrompt] = useState("");
  const [humanScore, setHumanScore] = useState(8);
  const [humanFeedback, setHumanFeedback] = useState("");
  const [finalSummary, setFinalSummary] = useState(null);

  // Candidate Black Box Analytics
  const [visionMetrics, setVisionMetrics] = useState({ eyeContact: 0, attention: 0, confidence: 0 });
  const [wordCount, setWordCount] = useState(0);

  const socketRef = useRef(null);
  const pcRef = useRef(null);
  const localStreamRef = useRef(null);
  const localVideoRef = useRef(null);
  const remoteVideoRef = useRef(null);

  // MediaPipe & Speech refs
  const landmarkerRef = useRef(null);
  const animRef = useRef(null);
  const statsRef = useRef({ total: 0, focused: 0, eye: 0 });
  const recognitionRef = useRef(null);
  const callStartRef = useRef(0);
  const transcriptRef = useRef("");

  useEffect(() => {
    if (defaultCandidateName && !userName) {
      setUserName(defaultCandidateName);
    }
  }, [defaultCandidateName]);

  useEffect(() => {
    return () => {
      leaveCall();
    };
  }, []);

  const generateRoomCode = () => {
    const code = "IBB-" + Math.floor(1000 + Math.random() * 9000);
    setRoomId(code);
  };

  const startCandidateAnalytics = async (videoEl) => {
    try {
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

      const loop = () => {
        if (videoEl && landmarkerRef.current && videoEl.readyState >= 2) {
          const res = landmarkerRef.current.detectForVideo(videoEl, performance.now());
          statsRef.current.total += 1;
          if (res.faceLandmarks?.length > 0) {
            const lm = res.faceLandmarks[0];
            const offset =
              Math.abs(lm[1].x - (lm[234].x + lm[454].x) / 2) /
              (Math.abs(lm[454].x - lm[234].x) || 0.01);
            if (offset < 0.18) statsRef.current.focused += 1;
            if (offset < 0.12) statsRef.current.eye += 1;

            const att = Math.round((statsRef.current.focused / statsRef.current.total) * 100);
            const eye = Math.round((statsRef.current.eye / statsRef.current.total) * 100);
            setVisionMetrics({
              eyeContact: eye,
              attention: att,
              confidence: Math.round((att + eye) / 2),
            });
          }
        }
        animRef.current = requestAnimationFrame(loop);
      };
      loop();
    } catch {
      // Ignore if MediaPipe unavailable
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
      const rec = new SpeechRecognition();
      rec.lang = "en-US";
      rec.continuous = true;
      rec.interimResults = false;
      rec.onresult = (e) => {
        for (let i = e.resultIndex; i < e.results.length; i++) {
          if (e.results[i].isFinal) {
            transcriptRef.current += " " + e.results[i][0].transcript;
            const words = transcriptRef.current.trim().split(/\s+/).filter(Boolean);
            setWordCount(words.length);
          }
        }
      };
      rec.start();
      recognitionRef.current = rec;
    }
  };

  // Safe Media Acquisition (Falls back to audio-only if camera is locked by another tab)
  const acquireMediaStream = async () => {
    try {
      const fullStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      setCamOff(false);
      setMicMuted(false);
      setInfoNote("");
      return fullStream;
    } catch (err) {
      if (err.name === "NotReadableError" || err.name === "AbortError" || err.name === "NotFoundError") {
        // Camera is in use by another tab/app -> join with Microphone only
        const audioOnlyStream = await navigator.mediaDevices.getUserMedia({ video: false, audio: true });
        setCamOff(true);
        setMicMuted(false);
        setInfoNote("Camera is currently used by another tab/app — joined with Microphone active.");
        return audioOnlyStream;
      }
      throw err;
    }
  };

  const joinCall = async () => {
    if (!userName.trim() || !roomId.trim()) {
      setError("Please enter your Name and a Room ID.");
      return;
    }
    setError("");
    setInfoNote("");
    setFinalSummary(null);

    try {
      const stream = await acquireMediaStream();
      localStreamRef.current = stream;
      setInCall(true);
      callStartRef.current = Date.now();
      statsRef.current = { total: 0, focused: 0, eye: 0 };
      transcriptRef.current = "";

      setTimeout(() => {
        if (localVideoRef.current) {
          localVideoRef.current.srcObject = stream;
          localVideoRef.current.play().catch(() => {});
          if (role === "candidate") startCandidateAnalytics(localVideoRef.current);
        }
      }, 100);
      const API_URL = import.meta.env.VITE_API_URL || (import.meta.env.PROD ? window.location.origin : "http://localhost:5000");
     const socket = io(API_URL);
      socketRef.current = socket;

      const pc = new RTCPeerConnection(ICE_SERVERS);
      pcRef.current = pc;

      stream.getTracks().forEach((track) => pc.addTrack(track, stream));

      pc.ontrack = (event) => {
        if (remoteVideoRef.current) {
          remoteVideoRef.current.srcObject = event.streams[0];
          remoteVideoRef.current.play().catch(() => {});
        }
      };

      pc.onicecandidate = (event) => {
        if (event.candidate) {
          socket.emit("webrtc-ice", { roomId, candidate: event.candidate });
        }
      };

      socket.emit("join-room", { roomId, role, userName });

      socket.on("peer-joined", async ({ role: peerRole, userName: peerName }) => {
        setPeerStatus(`Connected with ${peerName} (${peerRole})`);
        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);
        socket.emit("webrtc-offer", { roomId, offer });
      });

      socket.on("webrtc-offer", async ({ offer }) => {
        setPeerStatus("Connected in live video call");
        await pc.setRemoteDescription(new RTCSessionDescription(offer));
        const answer = await pc.createAnswer();
        await pc.setLocalDescription(answer);
        socket.emit("webrtc-answer", { roomId, answer });
      });

      socket.on("webrtc-answer", async ({ answer }) => {
        await pc.setRemoteDescription(new RTCSessionDescription(answer));
      });

      socket.on("webrtc-ice", async ({ candidate }) => {
        try {
          await pc.addIceCandidate(new RTCIceCandidate(candidate));
        } catch {}
      });

      socket.on("receive-live-question", ({ questionText }) => {
        setActivePrompt(questionText);
      });

      socket.on("human-evaluation-received", ({ score, feedback }) => {
        const mins = Math.max((Date.now() - callStartRef.current) / 60000, 0.1);
        const wpm = Math.round(transcriptRef.current.trim().split(/\s+/).filter(Boolean).length / mins);
        setFinalSummary({
          interviewerScore: score,
          interviewerFeedback: feedback,
          eyeContact: statsRef.current.total
            ? Math.round((statsRef.current.eye / statsRef.current.total) * 100)
            : 0,
          attention: statsRef.current.total
            ? Math.round((statsRef.current.focused / statsRef.current.total) * 100)
            : 0,
          wpm,
        });
      });

      socket.on("peer-left", () => {
        setPeerStatus("The other participant left the call.");
        if (remoteVideoRef.current) remoteVideoRef.current.srcObject = null;
      });
    } catch (err) {
      setError(`Microphone/Camera access error: ${err.message}`);
      setInCall(false);
    }
  };

  // Properly Mute/Unmute Microphone Track & Speech Recognition
  const toggleMic = () => {
    const stream = localStreamRef.current;
    if (!stream) return;

    const nextMuted = !micMuted;
    stream.getAudioTracks().forEach((track) => {
      track.enabled = !nextMuted;
    });
    setMicMuted(nextMuted);
  };

  // Physically Stop Camera Track on OFF (releases hardware lock) and Re-acquire on ON
  const toggleCam = async () => {
    const stream = localStreamRef.current;
    if (!stream) return;

    if (!camOff) {
      // Turn Camera OFF & release hardware lock
      stream.getVideoTracks().forEach((track) => {
        track.stop();
        stream.removeTrack(track);
      });
      if (localVideoRef.current) {
        localVideoRef.current.srcObject = stream;
      }
      setCamOff(true);
    } else {
      // Turn Camera ON
      try {
        setError("");
        const camStream = await navigator.mediaDevices.getUserMedia({ video: true });
        const newVideoTrack = camStream.getVideoTracks()[0];
        stream.addTrack(newVideoTrack);

        if (pcRef.current) {
          const sender = pcRef.current.getSenders().find((s) => s.track?.kind === "video");
          if (sender) {
            await sender.replaceTrack(newVideoTrack);
          } else {
            pcRef.current.addTrack(newVideoTrack, stream);
          }
        }

        if (localVideoRef.current) {
          localVideoRef.current.srcObject = stream;
          localVideoRef.current.play().catch(() => {});
        }
        setCamOff(false);
        setInfoNote("");
      } catch (err) {
        setError("Cannot turn camera ON while another tab is using it. Turn it OFF in the other tab first.");
      }
    }
  };

  const sendLiveQuestion = () => {
    if (!liveQuestionInput.trim() || !socketRef.current) return;
    setActivePrompt(liveQuestionInput);
    socketRef.current.emit("send-live-question", { roomId, questionText: liveQuestionInput });
    setLiveQuestionInput("");
  };

  const submitEvaluation = () => {
    if (!socketRef.current) return;
    socketRef.current.emit("submit-human-evaluation", {
      roomId,
      score: humanScore,
      feedback: humanFeedback || "Good communication and technical clarity.",
    });
  };

  const leaveCall = () => {
    cancelAnimationFrame(animRef.current);
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }
    if (localStreamRef.current) {
      localStreamRef.current.getTracks().forEach((t) => t.stop());
      localStreamRef.current = null;
    }
    if (pcRef.current) {
      pcRef.current.close();
      pcRef.current = null;
    }
    if (socketRef.current) {
      socketRef.current.disconnect();
      socketRef.current = null;
    }
    setInCall(false);
    setCamOff(false);
    setMicMuted(false);
    setPeerStatus("Waiting for other participant to join...");
  };

  return (
    <div style={{ marginTop: "10px" }}>
      {error && <p style={{ color: "#dc2626", textAlign: "center", fontWeight: "500" }}>{error}</p>}
      {infoNote && <p style={{ color: "#d97706", textAlign: "center", fontSize: "13px" }}>{infoNote}</p>}

      {!inCall ? (
        <div style={{ background: "#f8fafc", border: "1px solid #cbd5e1", padding: "22px", borderRadius: "10px", maxWidth: "560px", margin: "0 auto" }}>
          <h3 style={{ marginTop: 0 }}>
            1-on-1 Human Video Interview {isAssessmentMode ? "(Live Evaluation)" : "(Peer Practice)"}
          </h3>
          <p style={{ fontSize: "13px", color: "#475569" }}>
            Both Camera and Microphone are active during the call. Share the Room ID with your interviewer or candidate (video is not saved to database).
          </p>

          <div style={{ display: "flex", flexDirection: "column", gap: "12px", marginTop: "14px" }}>
            <div>
              <label style={{ display: "block", fontWeight: "bold", marginBottom: "4px" }}>Your Role</label>
              <select value={role} onChange={(e) => setRole(e.target.value)} style={{ width: "100%", padding: "10px" }}>
                <option value="candidate">Candidate (Giving Interview)</option>
                <option value="interviewer">Interviewer / Mentor (Taking Interview)</option>
              </select>
            </div>

            <div>
              <label style={{ display: "block", fontWeight: "bold", marginBottom: "4px" }}>Your Name *</label>
              <input
                value={userName}
                onChange={(e) => setUserName(e.target.value)}
                placeholder="Enter your name"
                style={{ width: "100%", padding: "10px", boxSizing: "border-box" }}
              />
            </div>

            <div>
              <label style={{ display: "block", fontWeight: "bold", marginBottom: "4px" }}>Meeting Room ID *</label>
              <div style={{ display: "flex", gap: "8px" }}>
                <input
                  value={roomId}
                  onChange={(e) => setRoomId(e.target.value.toUpperCase())}
                  placeholder="e.g., IBB-4821"
                  style={{ flex: 1, padding: "10px" }}
                />
                <button type="button" onClick={generateRoomCode} style={{ padding: "10px 14px", cursor: "pointer" }}>
                  Generate ID
                </button>
              </div>
            </div>

            <button
              onClick={joinCall}
              style={{ padding: "12px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "6px", fontSize: "15px", fontWeight: "bold", cursor: "pointer", marginTop: "6px" }}
            >
              Join Live Video Room
            </button>
          </div>
        </div>
      ) : (
        <div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", background: "#e2e8f0", padding: "10px 16px", borderRadius: "8px", marginBottom: "14px", flexWrap: "wrap", gap: "8px" }}>
            <span><strong>Room:</strong> {roomId} | <strong>You:</strong> {userName} ({role})</span>
            <span style={{ fontSize: "13px", color: "#1e293b" }}>{peerStatus}</span>
          </div>

          {/* 2-Tile Video Call Grid */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "16px", background: "#0f172a", padding: "18px", borderRadius: "12px", color: "#fff" }}>
            <div style={{ background: "#1e293b", padding: "12px", borderRadius: "8px", textAlign: "center", position: "relative" }}>
              <div style={{ fontSize: "13px", marginBottom: "6px", color: "#94a3b8" }}>
                You ({role}) {micMuted && <span style={{ color: "#f87171", fontWeight: "bold" }}>• MIC MUTED</span>}
              </div>

              <div style={{ position: "relative", width: "100%", height: "200px", background: "#020617", borderRadius: "6px", overflow: "hidden" }}>
                <video
                  ref={localVideoRef}
                  muted
                  playsInline
                  style={{
                    width: "100%",
                    height: "100%",
                    objectFit: "cover",
                    transform: "scaleX(-1)",
                    display: camOff ? "none" : "block",
                  }}
                />
                {camOff && (
                  <div style={{ width: "100%", height: "100%", display: "flex", alignItems: "center", justifyContent: "center", color: "#94a3b8", fontSize: "14px" }}>
                    Camera is OFF
                  </div>
                )}
              </div>

              {role === "candidate" && !camOff && (
                <div style={{ fontSize: "12px", marginTop: "8px", color: "#38bdf8" }}>
                  Live Black Box: Eye {visionMetrics.eyeContact}% • Focus {visionMetrics.attention}% • Words: {wordCount}
                </div>
              )}
            </div>

            <div style={{ background: "#1e293b", padding: "12px", borderRadius: "8px", textAlign: "center" }}>
              <div style={{ fontSize: "13px", marginBottom: "6px", color: "#94a3b8" }}>
                Remote Participant ({role === "candidate" ? "Interviewer" : "Candidate"})
              </div>
              <video ref={remoteVideoRef} playsInline style={{ width: "100%", height: "200px", background: "#020617", borderRadius: "6px", objectFit: "cover" }} />
            </div>
          </div>

          {/* Call Media Controls */}
          <div style={{ display: "flex", justifyContent: "center", gap: "12px", margin: "14px 0" }}>
            <button
              type="button"
              onClick={toggleMic}
              style={{ padding: "9px 16px", background: micMuted ? "#dc2626" : "#334155", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontWeight: "bold" }}
            >
              {micMuted ? "Unmute Mic" : "Mute Mic"}
            </button>

            <button
              type="button"
              onClick={toggleCam}
              style={{ padding: "9px 16px", background: camOff ? "#dc2626" : "#334155", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontWeight: "bold" }}
            >
              {camOff ? "Turn Camera ON" : "Turn Camera OFF"}
            </button>

            <button
              type="button"
              onClick={leaveCall}
              style={{ padding: "9px 18px", background: "#dc2626", color: "#fff", border: "none", borderRadius: "6px", fontWeight: "bold", cursor: "pointer" }}
            >
              End Call
            </button>
          </div>

          {activePrompt && (
            <div style={{ background: "#eff6ff", border: "1px solid #93c5fd", padding: "14px", borderRadius: "8px", marginBottom: "14px" }}>
              <strong>Current Interview Question:</strong> {activePrompt}
            </div>
          )}

          {role === "interviewer" && (
            <div style={{ background: "#f8fafc", border: "1px solid #cbd5e1", padding: "16px", borderRadius: "8px", marginTop: "12px" }}>
              <h4 style={{ marginTop: 0 }}>Interviewer Live Controls</h4>
              <div style={{ display: "flex", gap: "8px", marginBottom: "14px" }}>
                <input
                  value={liveQuestionInput}
                  onChange={(e) => setLiveQuestionInput(e.target.value)}
                  placeholder="Type a question to display on candidate's screen..."
                  style={{ flex: 1, padding: "9px" }}
                />
                <button type="button" onClick={sendLiveQuestion} style={{ padding: "9px 16px", background: "#2563eb", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer" }}>
                  Push Question
                </button>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: "10px", alignItems: "center" }}>
                <label><strong>Score (0–10):</strong></label>
                <input type="number" min="0" max="10" value={humanScore} onChange={(e) => setHumanScore(Number(e.target.value))} style={{ width: "65px", padding: "8px" }} />
                <input
                  value={humanFeedback}
                  onChange={(e) => setHumanFeedback(e.target.value)}
                  placeholder="Final remarks for candidate..."
                  style={{ flex: 1, minWidth: "200px", padding: "8px" }}
                />
                <button type="button" onClick={submitEvaluation} style={{ padding: "9px 16px", background: "#16a34a", color: "#fff", border: "none", borderRadius: "6px", fontWeight: "bold", cursor: "pointer" }}>
                  Send Final Scorecard
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {finalSummary && (
        <div style={{ border: "2px solid #16a34a", background: "#f0fdf4", padding: "18px", borderRadius: "8px", marginTop: "16px" }}>
          <h3 style={{ marginTop: 0 }}>1-on-1 Interview Scorecard (Session Summary)</h3>
          <p><strong>Interviewer Score:</strong> {finalSummary.interviewerScore} / 10</p>
          <p><strong>Interviewer Feedback:</strong> {finalSummary.interviewerFeedback}</p>
          <p><strong>Black Box Behavioral Metrics:</strong> Eye Contact {finalSummary.eyeContact}% • Attention {finalSummary.attention}% • Speaking Pace ~{finalSummary.wpm} WPM</p>
        </div>
      )}
    </div>
  );
}
