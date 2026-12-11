import express from "express";
import http from "http";
import { Server } from "socket.io";
import cors from "cors";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import mongoose from "mongoose";
import "dotenv/config";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const QUESTIONS_FILE = path.join(__dirname, "questions.json");

const allowedOrigins = [
  "http://localhost:5173",
  process.env.CLIENT_URL,
].filter(Boolean);

const app = express();
const server = http.createServer(app);
const io = new Server(server, {
  cors: {
    origin: allowedOrigins.length > 1 ? allowedOrigins : "*",
    methods: ["GET", "POST"],
  },
});

const PORT = process.env.PORT || 5000;

app.use(
  cors({
    origin: allowedOrigins.length > 1 ? allowedOrigins : "*",
  })
);
app.use(express.json());

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

// MongoDB Connection (Uses MongoDB Atlas MONGO_URI from .env)
const mongoUri = process.env.MONGO_URI || "mongodb://127.0.0.1:27017/interview-black-box";
mongoose
  .connect(mongoUri)
  .then(() => console.log("Connected to MongoDB Atlas (interview-black-box)"))
  .catch((err) => console.error("MongoDB connection error:", err.message));

// Explicit Sub-Schema for each evaluated question
const questionDetailSchema = new mongoose.Schema(
  {
    questionId: { type: Number },
    type: { type: String },
    difficulty: { type: String },
    question: { type: String },
    userAnswer: { type: String },
    actualAnswer: { type: String },
    isCorrect: { type: Boolean },
    score: { type: Number },
    feedback: { type: String },
  },
  { _id: false }
);

// Schema for Formal MCQ & Coding Assessment Results
const testResultSchema = new mongoose.Schema({
  candidateName: { type: String, required: true },
  subject: { type: String, required: true },
  level: { type: String, required: true },
  totalQuestions: { type: Number, required: true },
  attemptedCount: { type: Number, required: true },
  correctCount: { type: Number, required: true },
  totalScore: { type: Number, required: true },
  maxScore: { type: Number, required: true },
  details: [questionDetailSchema],
  submittedAt: { type: Date, default: Date.now },
});

const TestResult = mongoose.model("TestResult", testResultSchema);

const SUBJECTS = [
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

function loadQuestionBank() {
  if (!fs.existsSync(QUESTIONS_FILE)) {
    throw new Error("questions.json file was not found inside the server directory.");
  }
  return JSON.parse(fs.readFileSync(QUESTIONS_FILE, "utf-8"));
}

function analyzeSpeech(transcript, durationSeconds) {
  const cleanText = transcript.trim();
  const words = cleanText ? cleanText.split(/\s+/) : [];
  const wordCount = words.length;
  const minutes = durationSeconds > 0 ? durationSeconds / 60 : 0;
  const wpm = minutes > 0 ? Math.round(wordCount / minutes) : 0;

  const fillerPatterns = /\b(um|uh|er|ah|like|basically|actually|literally|you know|sort of|kind of)\b/gi;
  const fillerMatches = cleanText.match(fillerPatterns) || [];
  const fillerCount = fillerMatches.length;

  let paceStatus = "Not measured (Typed answer)";
  if (durationSeconds > 0) {
    if (wpm < 110) paceStatus = "Too Slow (Aim for 120–150 WPM)";
    else if (wpm <= 160) paceStatus = "Optimal Interview Pace";
    else paceStatus = "Too Fast (Slow down slightly for clarity)";
  }

  return {
    wordCount,
    durationSeconds: Math.round(durationSeconds),
    wpm,
    fillerCount,
    fillerWords: [...new Set(fillerMatches.map((w) => w.toLowerCase()))],
    paceStatus,
  };
}

// --- SOCKET.IO SIGNALING FOR 1-ON-1 HUMAN VIDEO INTERVIEW ---
io.on("connection", (socket) => {
  socket.on("join-room", ({ roomId, role, userName }) => {
    const cleanRoom = roomId.trim().toUpperCase();
    socket.join(cleanRoom);
    socket.data = { roomId: cleanRoom, role, userName };
    socket.to(cleanRoom).emit("peer-joined", { role, userName, peerId: socket.id });
  });

  socket.on("webrtc-offer", ({ roomId, offer }) => {
    socket.to(roomId.trim().toUpperCase()).emit("webrtc-offer", { offer });
  });

  socket.on("webrtc-answer", ({ roomId, answer }) => {
    socket.to(roomId.trim().toUpperCase()).emit("webrtc-answer", { answer });
  });

  socket.on("webrtc-ice", ({ roomId, candidate }) => {
    socket.to(roomId.trim().toUpperCase()).emit("webrtc-ice", { candidate });
  });

  socket.on("send-live-question", ({ roomId, questionText }) => {
    socket.to(roomId.trim().toUpperCase()).emit("receive-live-question", { questionText });
  });

  socket.on("submit-human-evaluation", ({ roomId, score, feedback }) => {
    io.to(roomId.trim().toUpperCase()).emit("human-evaluation-received", { score, feedback });
  });

  socket.on("disconnect", () => {
    if (socket.data?.roomId) {
      socket.to(socket.data.roomId).emit("peer-left", { role: socket.data.role });
    }
  });
});

// --- REST API ENDPOINTS ---
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", message: "Backend server is running." });
});

app.get("/api/subjects", (req, res) => {
  res.json({ subjects: SUBJECTS });
});

// Single Question Endpoint (Practice Mode & AI Interview)
app.post("/api/questions", async (req, res) => {
  const { subject, questionType = "all", mode = "curated" } = req.body;
  if (!subject) return res.status(400).json({ error: "Please select a subject." });

  if (mode === "curated") {
    try {
      const bank = loadQuestionBank();
      const filtered = bank.filter(
        (q) => q.subject === subject && (questionType === "all" || q.type === questionType)
      );
      if (filtered.length > 0) {
        const randomQ = filtered[Math.floor(Math.random() * filtered.length)];
        return res.json({ ...randomQ, source: "curated" });
      }
      return res.status(404).json({ error: `No curated ${questionType} questions found for ${subject}.` });
    } catch (err) {
      return res.status(500).json({ error: err.message });
    }
  }

  try {
    const targetType = questionType === "all" ? "conceptual" : questionType;
    if (targetType === "mcq") {
      const prompt = `Generate one technical MCQ interview question on "${subject}".
Return ONLY valid JSON with no markdown:
{
  "type": "mcq",
  "question": "...",
  "options": ["Option A", "Option B", "Option C", "Option D"],
  "correctOption": "Exact text of correct option",
  "referenceAnswer": "One sentence explanation"
}`;
      const result = await ai.models.generateContent({
        model: "gemini-3.5-flash-lite",
        contents: prompt,
      });
      const parsed = JSON.parse(result.text.replace(/```json|```/g, "").trim());
      return res.json({ subject, ...parsed, source: "gemini" });
    }

    const typeInstruction =
      targetType === "code"
        ? "Ask a practical short coding problem where the candidate writes code and explains complexity."
        : "Ask a clear conceptual technical interview question.";

    const result = await ai.models.generateContent({
      model: "gemini-3.5-flash-lite",
      contents: `Generate one technical interview question on "${subject}". ${typeInstruction} Return only the question text.`,
    });

    res.json({
      subject,
      type: targetType,
      question: result.text.trim(),
      referenceAnswer: "",
      source: "gemini",
    });
  } catch (error) {
    res.status(500).json({ error: "Failed to generate question from AI. Please try again." });
  }
});

// Single Answer Evaluation (Practice & AI Interview — NOT saved to DB)
app.post("/api/evaluate", async (req, res) => {
  const { subject, type, question, answer, correctOption, referenceAnswer, durationSeconds = 0 } = req.body;
  if (!question || !answer) return res.status(400).json({ error: "Question and answer are required." });

  if (type === "mcq") {
    const isCorrect = answer.trim() === correctOption?.trim();
    return res.json({
      score: isCorrect ? 10 : 0,
      strengths: isCorrect
        ? `Correct! "${answer}" is the right answer.`
        : `Incorrect. You selected "${answer}", whereas the correct answer is "${correctOption}".`,
      improvements: referenceAnswer || "Review this core concept.",
      speechMetrics: null,
    });
  }

  const speechMetrics = type === "conceptual" ? analyzeSpeech(answer, durationSeconds) : null;

  try {
    const refSection = referenceAnswer ? `Expected Reference Solution:\n${referenceAnswer}` : "";
    const prompt = `You are a senior technical interviewer evaluating a ${type} response for ${subject}.
Question: ${question}
${refSection}
Candidate's Submission:
${answer}

Return ONLY valid JSON with no markdown:
{
  "score": <integer 0 to 10>,
  "strengths": "<one clear sentence on what was right>",
  "improvements": "<one clear sentence on what to improve>"
}`;

    const result = await ai.models.generateContent({
      model: "gemini-3.5-flash-lite",
      contents: prompt,
    });

    const cleanJson = result.text.replace(/```json|```/g, "").trim();
    res.json({ ...JSON.parse(cleanJson), speechMetrics });
  } catch (error) {
    res.status(500).json({ error: "Failed to evaluate answer. Please try again." });
  }
});

// ASSESSMENT TEST: Start Test (Hides answers during test)
app.post("/api/test/start", (req, res) => {
  const { subject, level = "Combined", count = 10, includeCode = true } = req.body;
  if (!subject) return res.status(400).json({ error: "Please select a subject." });

  try {
    const bank = loadQuestionBank();
    let pool = bank.filter((q) => q.subject === subject);

    if (level !== "Combined") {
      pool = pool.filter((q) => q.difficulty?.toLowerCase() === level.toLowerCase());
    }

    pool = pool.filter((q) => q.type === "mcq" || (includeCode && q.type === "code"));
    if (pool.length === 0) {
      return res.status(404).json({ error: `No questions available for ${subject} (${level}).` });
    }

    const shuffled = [...pool].sort(() => Math.random() - 0.5).slice(0, Number(count));
    const sanitized = shuffled.map((q) => ({
      id: q.id,
      subject: q.subject,
      difficulty: q.difficulty,
      type: q.type,
      question: q.question,
      options: q.options || [],
    }));

    res.json({ questions: sanitized });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// ASSESSMENT TEST: Submit Full Test, Grade & Save ONLY MCQ/Code Results to MongoDB
app.post("/api/test/submit", async (req, res) => {
  const { candidateName, subject, level, responses } = req.body;
  if (!candidateName?.trim() || !Array.isArray(responses) || responses.length === 0) {
    return res.status(400).json({ error: "Candidate name and test responses are required." });
  }

  try {
    const bank = loadQuestionBank();
    const bankMap = new Map(bank.map((q) => [q.id, q]));

    let attemptedCount = 0;
    let correctCount = 0;
    let totalScore = 0;
    const maxScore = responses.length * 10;
    const details = [];

    for (const item of responses) {
      const original = bankMap.get(item.questionId);
      if (!original) continue;

      const userAns = (item.userAnswer || "").trim();
      const isAttempted = userAns.length > 0;
      if (isAttempted) attemptedCount += 1;

      const actualAns =
        original.type === "mcq"
          ? `${original.correctOption} — ${original.referenceAnswer || ""}`
          : original.referenceAnswer || "Refer to standard solution.";

      if (!isAttempted) {
        details.push({
          questionId: original.id,
          type: original.type,
          difficulty: original.difficulty,
          question: original.question,
          userAnswer: "Not Attempted",
          actualAnswer: actualAns,
          isCorrect: false,
          score: 0,
          feedback: "Question was skipped.",
        });
        continue;
      }

      if (original.type === "mcq") {
        const isCorrect = userAns === original.correctOption?.trim();
        const qScore = isCorrect ? 10 : 0;
        if (isCorrect) correctCount += 1;
        totalScore += qScore;

        details.push({
          questionId: original.id,
          type: "mcq",
          difficulty: original.difficulty,
          question: original.question,
          userAnswer: userAns,
          actualAnswer: actualAns,
          isCorrect,
          score: qScore,
          feedback: isCorrect ? "Correct option selected." : `Correct option is "${original.correctOption}".`,
        });
      } else {
        let qScore = 0;
        let feedback = "Evaluated against reference solution.";
        try {
          const prompt = `Evaluate this coding test answer out of 10.
Question: ${original.question}
Expected Solution: ${original.referenceAnswer}
Candidate Code: ${userAns}

Return ONLY valid JSON:
{"score": <integer 0 to 10>, "feedback": "<concise 1-sentence evaluation>"}`;

          const aiRes = await ai.models.generateContent({
            model: "gemini-3.5-flash-lite",
            contents: prompt,
          });
          const parsed = JSON.parse(aiRes.text.replace(/```json|```/g, "").trim());
          qScore = Number(parsed.score) || 0;
          feedback = parsed.feedback || feedback;
        } catch {
          qScore = 5;
          feedback = "Submitted code recorded; compare with reference solution.";
        }

        const isCorrect = qScore >= 6;
        if (isCorrect) correctCount += 1;
        totalScore += qScore;

        details.push({
          questionId: original.id,
          type: original.type,
          difficulty: original.difficulty,
          question: original.question,
          userAnswer: userAns,
          actualAnswer: actualAns,
          isCorrect,
          score: qScore,
          feedback,
        });
      }
    }

    const savedReport = await TestResult.create({
      candidateName: candidateName.trim(),
      subject,
      level,
      totalQuestions: responses.length,
      attemptedCount,
      correctCount,
      totalScore,
      maxScore,
      details,
    });

    res.json({ report: savedReport });
  } catch (error) {
    console.error("Test submit error:", error);
    res.status(500).json({ error: `Submit failed: ${error.message}` });
  }
});

// Fetch Saved Assessment Results from MongoDB
app.get("/api/results", async (req, res) => {
  try {
    const { name } = req.query;
    const filter = name ? { candidateName: { $regex: name.trim(), $options: "i" } } : {};
    const results = await TestResult.find(filter).sort({ submittedAt: -1 }).limit(30);
    res.json({ results });
  } catch (error) {
    res.status(500).json({ error: "Failed to fetch saved results from MongoDB." });
  }
});

// Serve Built React Frontend (Single-Service Production Setup)
const clientDistPath = path.join(__dirname, "../client/dist");
if (fs.existsSync(clientDistPath)) {
  app.use(express.static(clientDistPath));
  app.use((req, res, next) => {
    if (req.method === "GET" && !req.path.startsWith("/api") && !req.path.startsWith("/socket.io")) {
      return res.sendFile(path.join(clientDistPath, "index.html"));
    }
    next();
  });
}

server.listen(PORT, () => {
  console.log(`Server & UI running at http://localhost:${PORT}`);
});
