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
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { TaskType } from "@google/generative-ai";
import fs from "fs"
import { PDFParse } from "pdf-parse";
import { QdrantVectorStore } from "@langchain/qdrant";
import { OpenAIEmbeddings } from "@langchain/openai";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters"
import { HumanMessage, SystemMessage } from "@langchain/core/messages";
const app = express();

app.use(express.json());
const port = process.env.PORT || 3000;


const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0.7,
    maxTokens: 200,
    maxRetries: 2
})
const embeddings = new GoogleGenerativeAIEmbeddings({
    model: "gemini-embedding-001"
})

const vectorStore = await QdrantVectorStore.fromExistingCollection(embeddings, {
    url: process.env.QDRANT_URL,
    collectionName: "langchainjs-testing",
});

const upload = async () => {
    const pdfPath = "./knowledge.pdf"
    const buffer = fs.readFileSync(pdfPath)
    const pdfResult = new PDFParse({ data: buffer })
    const result = await pdfResult.getText()
    const text = result.text
    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize: 500,
        chunkOverlap: 100
    })
    const docs = await splitter.createDocuments([text])
    await vectorStore.addDocuments(docs)
}


app.get("/", (req, res) => {
    return res.status(200).json({ status: "ok" });
});

app.post("/ai", async (req, res) => {

    const { input } = req.body;

    const docs = await vectorStore.similaritySearch(input, 5)
    const context = docs.map((d) => d.pageContent).join("\n")

    const response = await llm.invoke([
        new SystemMessage(`You are a RAG AI assistant.

STRICT RULES:
- Answer ONLY from context
- Do not use outside knowledge
- If answer not found say:
  "I don't know from uploaded PDF."

Context:
${context}`)
        ,
        new HumanMessage(input)
    ])

    return res.status(200).json({ "ai:": response.content })

}
)

app.listen(port, () => {
    console.log(`server running at the port ${port}`)
})
