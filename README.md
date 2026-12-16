# Syllabus and Question-Paper Assistant

A local Streamlit app that turns a syllabus and previous-year papers into a three-subject study dashboard. It uses Ollama for chat and embeddings, ChromaDB for source retrieval, LangChain for text splitting, and Pandas for historical counts.

## Run on Windows

Install 64-bit Python 3.11 or 3.12, [Ollama](https://ollama.com/download), and Tesseract OCR for scanned PDFs. The bundled sample uses OCR. Ensure `tesseract --list-langs` works in PowerShell and includes `eng`. Install the appropriate language pack and change **Tesseract language** for other languages.

Open PowerShell in the project directory and create the environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

Use `py -3.11` if you installed Python 3.11. On macOS or Linux, use `python3 -m venv .venv` and `.venv/bin/python` in place of the Windows Python commands.

Ollama must be running. On Windows, open the Ollama desktop app. If running Ollama from a terminal and the server is stopped, use `ollama serve` in a separate terminal. Once dependencies and both models have downloaded, analysis can run offline. Ollama can also be started with `OLLAMA_NO_CLOUD=1`; restart it after changing that setting.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open [the local dashboard](http://localhost:8501). Change the models or Ollama port under **Local models**. The app only connects to Ollama on loopback. For smaller machines, install a smaller model such as `qwen2.5:3b` and select it in the app. Smaller models can miss topics and may return fewer verified matches. Model defaults can also be set with `OLLAMA_CHAT_MODEL` and `OLLAMA_EMBED_MODEL`.

## Analyze a subject

1. Select any three of Artificial Intelligence, Computer Networks, Software Engineering, and Project Management.
2. Choose **Bundled sample** to use the provided `Resources` directory, or upload one syllabus and 3–5 distinct papers for each selected subject. Uploads accept PDF, DOCX, UTF-8 TXT, and Markdown. Use physical PDF page ranges when a syllabus includes several courses. Use **Force OCR** for a poor text layer and mark scans that show two facing pages in one image.
3. Select **Analyze documents**. OCR and model processing can take several minutes on a CPU.
4. Open the syllabus, topic frequency, practice questions, or document chat for any analyzed subject. Select a topic in the frequency view to check the historical questions behind its counts, or download the current table as CSV.

The bundled documents provide two papers per course group. The combined Software Engineering and Project Management syllabus is split using its original modules. Software Engineering uses Modules 1–4 and Project Management uses Module 5. Both draw on the same two combined papers. The bundled syllabus and papers use differing course schemes and question coverage, so mappings use the prompt and syllabus text rather than equating their module numbers.

## Read the results

- **Total Occurrences** counts distinct question or lettered subquestion matches for a topic. Multi-topic prompts can contribute to several topics. Unit totals count unique prompts mapped to that unit.
- **Papers Appeared In** counts distinct analyzed papers with at least one match. A paper is excluded if no prompts could be extracted. Review processing notes for OCR issues and papers with zero matches.
- **Priority** uses paper coverage. High is at least 70%, Medium is above 40% and below 70%, Low is above 0% and at most 40%, and Unobserved means zero verified matches. Historical frequency gives no guarantee about future exams.
- **Page references** use physical PDF page numbers. DOCX and plain text have no fixed page numbers. The app exposes the extracted excerpts and labels left and right halves of spread scans.
- **Document chat** retrieves excerpts and can use computed Pandas counts. A syllabus that lists a concept without explaining it may support a coverage answer without supporting a detailed explanation.
- **AI-Generated / Predicted Questions** are practice prompts with syllabus references. The historical question list shows prompts extracted from papers.

Use the extracted syllabus and question evidence to check what the model matched, especially for incomplete scans, atypical question layouts, and syllabus revisions. Original uploads, generated results, and vector indexes are held in the running Streamlit session. A new local app session starts fresh.
