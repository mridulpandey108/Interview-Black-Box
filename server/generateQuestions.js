import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import "dotenv/config";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const QUESTIONS_FILE = path.join(__dirname, "questions.json");

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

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

// 35 Easy + 35 Medium + 30 Hard = 100 questions per subject
const BATCH_PLAN = [
  { difficulty: "Easy", type: "mcq", count: 20 },
  { difficulty: "Easy", type: "conceptual", count: 10 },
  { difficulty: "Easy", type: "code", count: 5 },
  { difficulty: "Medium", type: "mcq", count: 15 },
  { difficulty: "Medium", type: "conceptual", count: 10 },
  { difficulty: "Medium", type: "code", count: 10 },
  { difficulty: "Hard", type: "mcq", count: 10 },
  { difficulty: "Hard", type: "conceptual", count: 10 },
  { difficulty: "Hard", type: "code", count: 10 },
];

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function loadExisting() {
  if (!fs.existsSync(QUESTIONS_FILE)) return [];
  try {
    return JSON.parse(fs.readFileSync(QUESTIONS_FILE, "utf-8"));
  } catch {
    return [];
  }
}

async function generateBatch(subject, difficulty, type, count, existingTitles) {
  const formatInstruction =
    type === "mcq"
      ? `Each item MUST have: "type": "mcq", "question", "options" (array of 4 distinct strings), "correctOption" (exact match to one option), and "referenceAnswer" (1-sentence explanation).`
      : `Each item MUST have: "type": "${type}", "question" (${
          type === "code"
            ? "practical coding problem asking for code and complexity"
            : "clear technical interview question"
        }), and "referenceAnswer" (concise expected solution/key points).`;

  const avoidSample = existingTitles.slice(-15).join(" | ");

  const prompt = `Generate ${count} unique ${difficulty}-level technical interview questions for the subject "${subject}".
${formatInstruction}
Avoid repeating these recent questions: ${avoidSample}

Return ONLY a valid JSON array of ${count} objects with no markdown or extra text.`;

  const result = await ai.models.generateContent({
    model: "gemini-3.5-flash-lite",
    contents: prompt,
  });

  const cleanText = result.text.replace(/```json|```/g, "").trim();
  const parsed = JSON.parse(cleanText);
  if (!Array.isArray(parsed)) throw new Error("Response was not a JSON array");
  return parsed;
}

async function run() {
  if (!process.env.GEMINI_API_KEY) {
    console.error("ERROR: GEMINI_API_KEY is missing in server/.env");
    process.exit(1);
  }

  let allQuestions = loadExisting();
  let nextId = allQuestions.length > 0 ? Math.max(...allQuestions.map((q) => q.id || 0)) + 1 : 1;

  console.log(`Starting generation. Currently loaded: ${allQuestions.length} questions.`);

  for (const subject of SUBJECTS) {
    for (const batch of BATCH_PLAN) {
      const existingCount = allQuestions.filter(
        (q) =>
          q.subject === subject &&
          q.difficulty === batch.difficulty &&
          q.type === batch.type
      ).length;

      const needed = batch.count - existingCount;
      if (needed <= 0) {
        console.log(`[SKIP] ${subject} | ${batch.difficulty} | ${batch.type} already complete.`);
        continue;
      }

      console.log(`[GENERATING] ${subject} | ${batch.difficulty} | ${batch.type} (${needed} items)...`);
      try {
        const existingTitles = allQuestions
          .filter((q) => q.subject === subject)
          .map((q) => q.question);

        const items = await generateBatch(subject, batch.difficulty, batch.type, needed, existingTitles);

        for (const item of items) {
          allQuestions.push({
            id: nextId++,
            subject,
            difficulty: batch.difficulty,
            type: batch.type,
            question: item.question,
            ...(batch.type === "mcq" ? { options: item.options, correctOption: item.correctOption } : {}),
            referenceAnswer: item.referenceAnswer || "",
          });
        }

        fs.writeFileSync(QUESTIONS_FILE, JSON.stringify(allQuestions, null, 2), "utf-8");
        console.log(`  -> Saved! Total questions in bank: ${allQuestions.length}`);
        await sleep(1500); // Respect rate limits
      } catch (err) {
        console.error(`  -> Batch failed (${err.message}). Re-run script to resume this batch.`);
        await sleep(2500);
      }
    }
  }

  console.log(`\nDONE! Total questions saved in questions.json: ${allQuestions.length}`);
}

run();