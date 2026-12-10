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
const allowedOrigins = (process.env.CLIENT_URL || "http://localhost:5173")
    .split(",")
    .map((origin) => origin.trim().replace(/\/$/, ""))
    .filter(Boolean);
app.use(
    cors({
        origin: allowedOrigins,
    })
);
app.use(express.json());
const port = process.env.PORT || 3000;

// const ai = new GoogleGenAI({
//     apikey: process.env.GEMINI_API_KEY
// });

//api ke sath
// app.post("/ai", async (req, res) => {
//     const { input } = req.body;
//     const response = await ai.models.generateContent({
//         model: "gemini-4-hydrogen",
//         contents: input,
//         config: {
//                 systemInstruction: "You are a helpful assistant and your name is motabhai."
//             }
//     })
//     return res.status(200).json({ "ai:": response.text })
// })



//using langchain
//google
// const llm = new ChatGoogleGenerativeAI({
//     model: "gemini-4-hydrogen",
// })



const tool = new TavilySearch({
    maxResults: 5,
    topic: "general",

});

const checkpointer = new MemorySaver()
const tools = [tool]
const toolNode = new ToolNode(tools)
//groq
const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0.7,
    maxTokens: 200,
    maxRetries: 2
}).bindTools(tools)

// app.post("/ai", async (req, res) => {
//     const { input } = req.body;
//     const response = await llm.invoke([
//         { role: "system", content: "you are a assistent and your name is motabhai." },
//         { role: "human", content: input }
//     ])
//     return res.status(200).json({ "ai:": response.content })
// })

//using langgraph
// const State = Annotation.Root({
//     prompt: Annotation,
//     aiMsg: Annotation
// })




const callLLM = async (state) => {
    const response = await llm.invoke([
        { role: "system", content: "you are a assistent and your name is motabhai." },
        // { role: "human", content: state.messages[0].content }
        ...state.messages
    ])
    return { messages: [response] }
}

const shouldContinue = async (state) => {
    const lastMessage = state.messages[state.messages.length - 1]
    if (lastMessage.tool_calls?.length > 0) {
        return "tools"
    } else {
        return "__end__"
    }
}

const graph = new StateGraph(MessagesAnnotation)
    .addNode("agent", callLLM)
    .addNode("tools", toolNode)
    .addEdge("__start__", "agent")
    .addEdge("tools", "agent")
    .addConditionalEdges("agent", shouldContinue)
    .compile({ checkpointer: checkpointer });

app.get("/", (req, res) => {
    return res.status(200).json({ status: "ok" });
});

app.post("/ai", async (req, res) => {
    try {
        const { input } = req.body;
        if (!input || typeof input !== "string" || !input.trim()) {
            return res.status(400).json({ error: "Input is required." });
        }
        const response = await graph.invoke({
            messages: [
                {
                    role: "user",
                    content: input
                }
            ]
        }, { configurable: { thread_id: "1" } });

        return res.status(200).json({ "ai:": response.messages[response.messages.length - 1].content })
    } catch (error) {
        console.error("Error in /ai:", error);
        return res.status(500).json({ error: error.message || "Internal server error" });
    }
})

app.listen(port, () => {
    console.log(`server running at the port ${port}`)
})
