dotenv.config();
import express from "express";
import dotenv from "dotenv";
import cors from "cors";
import { GoogleGenAI } from "@google/genai";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai"
import { ChatGroq } from "@langchain/groq"
import { Annotation, MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";
const app = express();

app.use(express.json());
const port = process.env.PORT || 3000;


const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0.7,
    maxTokens: 200,
    maxRetries: 2
})

app.get("/", (req, res) => {
    return res.status(200).json({ status: "ok" });
});

app.post("/ai", async (req, res) => {
    try {
        const { input } = req.body;

        const response = await llm.invoke([

            {
                role: "user",
                content: input
            }
        ]
        )

        return res.status(200).json({ "ai:": response.content })
    } catch (error) {
        console.error("Error in /ai:", error);
        return res.status(500).json({ error: error.message || "Internal server error" });
    }
})

app.listen(port, () => {
    console.log(`server running at the port ${port}`)
})
