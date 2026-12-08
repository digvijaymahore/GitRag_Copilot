"use client";

import React, { useState, useEffect, useRef } from "react";
import { 
  Send, 
  Paperclip, 
  FolderGit2 as Github, 
  Bot, 
  User, 
  RefreshCw, 
  Code2, 
  Sparkles,
  Plus,
  MessageSquare,
  Pencil,
  Trash2,
  Check,
  X,
  Network,
  Upload,
  Link as LinkIcon
} from "lucide-react";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { vscDarkPlus } from "react-syntax-highlighter/dist/cjs/styles/prism";

interface Citation {
  source: string;
  content: string;
}

interface ImpactEntry {
  name: string;
  file_path: string;
  is_test: boolean;
  hop_distance: number;
}

interface ImpactScore {
  score: number;
  level: "LOW" | "MEDIUM" | "HIGH";
  raw_score: number;
  formula: string;
}

interface ImpactReport {
  target_name: string;
  found: boolean;
  summary: string;
  impact_score?: ImpactScore;
  direct_impact?: ImpactEntry[];
  indirect_impact?: ImpactEntry[];
  affected_tests?: { name: string; file_path: string }[];
  max_depth_reached?: number;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  impactReport?: ImpactReport;
}

interface ChatSession {
  id: string;
  title: string;
  messages: Message[];
  createdAt: number;
  repoLabel?: string; // which repo (URL or zip filename) is linked to this chat
}

/** Converts an ImpactReport into Mermaid flowchart syntax. Direct callers get a
 * solid "calls" arrow; indirect callers get a dashed arrow labeled with their hop
 * distance (we only know the hop COUNT, not the exact intermediate chain, so a
 * dashed direct-looking arrow with a hop-count label is the honest way to draw
 * this without fabricating intermediate nodes we don't actually have data for). */
function buildMermaidGraph(report: ImpactReport): string {
  const safeId = (name: string, idx: number) =>
    `n${idx}_${name.replace(/[^a-zA-Z0-9_]/g, "_")}`;

  const lines = ["graph TD", `  target["${report.target_name}"]:::target`];

  (report.direct_impact || []).forEach((entry, idx) => {
    const id = safeId(entry.name, idx);
    const label = entry.is_test ? `${entry.name} (test)` : entry.name;
    lines.push(`  ${id}["${label}"] -->|calls| target`);
    if (entry.is_test) lines.push(`  class ${id} testNode`);
  });

  (report.indirect_impact || []).forEach((entry, idx) => {
    const id = safeId(entry.name, idx + 1000);
    const label = entry.is_test ? `${entry.name} (test)` : entry.name;
    lines.push(`  ${id}["${label}"] -.->|${entry.hop_distance} hops| target`);
    if (entry.is_test) lines.push(`  class ${id} testNode`);
  });

  lines.push("  classDef target fill:#4f46e5,color:#fff,stroke:#818cf8;");
  lines.push("  classDef testNode fill:#78350f,color:#fde68a,stroke:#d97706;");

  return lines.join("\n");
}

function ImpactDiagram({ report }: { report: ImpactReport }) {
  const [svg, setSvg] = useState<string>("");
  const [renderError, setRenderError] = useState(false);

  const directCount = report.direct_impact?.length || 0;
  const indirectCount = report.indirect_impact?.length || 0;
  const totalNodes = directCount + indirectCount;

  useEffect(() => {
    if (!report.found || totalNodes === 0) return;
    let cancelled = false;

    import("mermaid")
      .then(async (mermaidModule) => {
        const mermaid = mermaidModule.default;
        mermaid.initialize({ startOnLoad: false, theme: "dark", securityLevel: "loose" });
        const graphDef = buildMermaidGraph(report);
        const uniqueId = `impact-diagram-${Math.random().toString(36).slice(2)}`;
        try {
          const { svg: renderedSvg } = await mermaid.render(uniqueId, graphDef);
          if (!cancelled) setSvg(renderedSvg);
        } catch (e) {
          console.error("Mermaid render error", e);
          if (!cancelled) setRenderError(true);
        }
      })
      .catch(() => setRenderError(true));

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [report.target_name, totalNodes]);

  if (!report.found) {
    return (
      <div className="mt-3 text-xs text-slate-400 border border-slate-800 rounded-lg p-3 bg-slate-900/40">
        {report.summary}
      </div>
    );
  }

  const levelColor =
    report.impact_score?.level === "HIGH"
      ? "bg-rose-600/30 text-rose-300 border-rose-500/30"
      : report.impact_score?.level === "MEDIUM"
      ? "bg-amber-600/30 text-amber-300 border-amber-500/30"
      : "bg-emerald-600/30 text-emerald-300 border-emerald-500/30";

  return (
    <div className="mt-3 border border-slate-800 rounded-lg p-3 bg-slate-900/40">
      {report.impact_score && (
        <span className={`inline-block text-xs font-semibold px-2 py-0.5 rounded border ${levelColor}`}>
          {report.impact_score.level} IMPACT — {report.impact_score.score}/10
        </span>
      )}

      {totalNodes === 0 ? (
        <div className="mt-2 text-xs text-slate-500">
          No known callers - this change appears isolated.
        </div>
      ) : renderError ? (
        <div className="mt-2 text-xs text-rose-400">Couldn't render the diagram.</div>
      ) : svg ? (
        <div className="mt-2 overflow-x-auto" dangerouslySetInnerHTML={{ __html: svg }} />
      ) : (
        <div className="mt-2 text-xs text-slate-500">Rendering diagram...</div>
      )}

      {report.affected_tests && report.affected_tests.length > 0 && (
        <div className="mt-2 text-xs text-amber-300">
          ⚠️ {report.affected_tests.length} test(s) may need review:{" "}
          {report.affected_tests.map((t) => t.name).join(", ")}
        </div>
      )}
    </div>
  );
}

interface GraphOverviewFile {
  file_path: string;
  language: string;
  is_test: boolean;
  entity_count: number;
}

interface GraphEntityNode {
  entity_id: string;
  name: string;
  type: string;
}

interface GraphNeighborNode {
  id: string;
  name: string;
  file_path: string;
}

/** Full interactive codebase map: expand-on-click, three levels deep
 * (files -> entities in a file -> callers/callees of an entity). Deliberately
 * never fetches the whole graph at once - that doesn't scale past a toy repo. */
function CodebaseMapModal({ sessionId, onClose }: { sessionId: string; onClose: () => void }) {
  const containerRef = useRef<HTMLDivElement>(null);
  const cyInstanceRef = useRef<any>(null);
  const expandedRef = useRef<Set<string>>(new Set());
  // Tracks which single file is currently "focused" (all other files hidden).
  // The overview grid packs files edge-to-edge with no free space between rows,
  // so an expanded file's entities had nowhere to go without visually spilling
  // into the row above/below - overlapping totally unrelated files. Focusing on
  // one file at a time (hiding the rest) removes that constraint entirely.
  const focusedFileIdRef = useRef<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [focusedFilePath, setFocusedFilePath] = useState<string | null>(null);

  function backToOverview() {
    const cy = cyInstanceRef.current;
    if (!cy) return;
    cy.nodes('[nodeType="entity"]').remove();
    cy.nodes('[nodeType="file"]').style("display", "element");
    expandedRef.current = new Set();
    focusedFileIdRef.current = null;
    setFocusedFilePath(null);
    cy.fit(cy.nodes('[nodeType="file"]'), 60);
  }

  useEffect(() => {
    let cancelled = false;

    // Runs a layout using ONLY the given elements as its universe - other nodes
    // on the canvas (hidden or not) are completely ignored by the algorithm, so
    // they can neither move nor be collided into. Elements already visible
    // before this expansion are locked first so only the newly-added ones
    // actually get positioned; everything the user already arranged stays put.
    function layoutLocal(cy: any, parentNode: any, added: any) {
      const alreadyVisible = cy.elements(":visible").difference(added);
      alreadyVisible.lock();
      const targetEles = alreadyVisible.union(added);
      const layout = targetEles.layout({
        name: "cose",
        animate: true,
        animationDuration: 300,
        nodeRepulsion: 400000,
        nodeOverlap: 20,
        idealEdgeLength: 120,
        gravity: 30,
        padding: 40,
        randomize: false,
        fit: false,
      } as any);
      layout.one("layoutstop", () => {
        alreadyVisible.unlock();
        cy.animate({ fit: { eles: added.union(parentNode), padding: 60 } }, { duration: 300 });
      });
      layout.run();
    }

    async function expandFile(cy: any, filePath: string, fileNodeId: string) {
      try {
        const res = await fetch(
          `http://localhost:8000/api/graph/${sessionId}/files/${encodeURIComponent(filePath)}/entities`
        );
        const json = await res.json();
        const entities: GraphEntityNode[] = json.entities || [];
        const newElements: any[] = [];

        // A brand-new node with no explicit "position" defaults to (0,0) in
        // Cytoscape. With randomize:false, cose uses each node's CURRENT position
        // as its starting point - so every entity from EVERY file you expand was
        // starting stacked at that same shared (0,0) origin and only spreading a
        // little locally from there, no matter which (locked, far-apart) file it
        // actually belonged to. That's what produced the hairball: long edges
        // stretching from each file across the whole canvas to one shared cluster.
        // Anchoring new nodes near their actual parent's position fixes this.
        const parentPos = cy.getElementById(fileNodeId).position();

        entities.forEach((e) => {
          const nodeId = `entity:${e.entity_id}`;
          if (cy.getElementById(nodeId).length === 0) {
            newElements.push({
              data: { id: nodeId, label: e.name, nodeType: "entity", entityId: e.entity_id, entityKind: e.type },
              position: {
                x: parentPos.x + (Math.random() - 0.5) * 80,
                y: parentPos.y + 70 + Math.random() * 60,
              },
            });
          }
          const edgeId = `${fileNodeId}->${nodeId}`;
          if (cy.getElementById(edgeId).length === 0) {
            newElements.push({ data: { id: edgeId, source: fileNodeId, target: nodeId } });
          }
        });

        const added = cy.add(newElements);
        layoutLocal(cy, cy.getElementById(fileNodeId), added);
      } catch (e) {
        console.error("Failed to expand file", e);
      }
    }

    async function expandEntity(cy: any, entityId: string, entityNodeId: string) {
      try {
        const res = await fetch(
          `http://localhost:8000/api/graph/${sessionId}/entities/${encodeURIComponent(entityId)}/neighbors`
        );
        const json = await res.json();
        if (!json.found) return;
        const newElements: any[] = [];

        // Same root cause as expandFile() - anchor new caller/callee nodes near
        // the entity they actually belong to instead of the shared (0,0) default.
        const parentPos = cy.getElementById(entityNodeId).position();

        (json.callers || []).forEach((c: GraphNeighborNode) => {
          const nodeId = `entity:${c.id}`;
          if (cy.getElementById(nodeId).length === 0) {
            newElements.push({
              data: { id: nodeId, label: c.name, nodeType: "entity", entityId: c.id, entityKind: "function" },
              position: {
                x: parentPos.x - 140 + (Math.random() - 0.5) * 80,
                y: parentPos.y + (Math.random() - 0.5) * 120,
              },
            });
          }
          const edgeId = `${nodeId}->${entityNodeId}`;
          if (cy.getElementById(edgeId).length === 0) {
            newElements.push({ data: { id: edgeId, source: nodeId, target: entityNodeId } });
          }
        });

        (json.callees || []).forEach((c: GraphNeighborNode) => {
          const nodeId = `entity:${c.id}`;
          if (cy.getElementById(nodeId).length === 0) {
            newElements.push({
              data: { id: nodeId, label: c.name, nodeType: "entity", entityId: c.id, entityKind: "function" },
              position: {
                x: parentPos.x + 140 + (Math.random() - 0.5) * 80,
                y: parentPos.y + (Math.random() - 0.5) * 120,
              },
            });
          }
          const edgeId = `${entityNodeId}->${nodeId}`;
          if (cy.getElementById(edgeId).length === 0) {
            newElements.push({ data: { id: edgeId, source: entityNodeId, target: nodeId } });
          }
        });

        // See the comments in expandFile() above - same reasoning applies here.
        const added = cy.add(newElements);
        layoutLocal(cy, cy.getElementById(entityNodeId), added);
      } catch (e) {
        console.error("Failed to expand entity", e);
      }
    }

    async function init() {
      const cytoscapeModule = await import("cytoscape");
      const cytoscape = cytoscapeModule.default;
      if (cancelled || !containerRef.current) return;

      const cy = cytoscape({
        container: containerRef.current,
        elements: [],
        style: [
          {
            selector: 'node[nodeType="file"]',
            style: {
              "background-color": "#4f46e5",
              label: "data(label)",
              color: "#fff",
              "font-size": 10,
              shape: "round-rectangle",
              width: "label",
              height: "label",
              padding: "8px",
              "text-halign": "center",
              "text-valign": "center",
              // File paths can be long, and width:"label" has no cap by default -
              // a handful of long paths would otherwise stretch into oversized
              // boxes that dominate the layout and throw off the whole map's
              // proportions once you ingest a real (non-toy) repo.
              "text-wrap": "wrap",
              "text-max-width": "160px",
            } as any,
          },
          { selector: 'node[nodeType="file"][?isTest]', style: { "background-color": "#d97706" } as any },
          {
            selector: 'node[nodeType="entity"]',
            style: {
              "background-color": "#10b981",
              label: "data(label)",
              color: "#fff",
              "font-size": 9,
              shape: "ellipse",
              width: "label",
              height: 20,
              padding: "6px",
              "text-halign": "center",
              "text-valign": "center",
            } as any,
          },
          { selector: 'node[entityKind="class"]', style: { "background-color": "#8b5cf6" } as any },
          { selector: 'node[entityKind="constant"]', style: { "background-color": "#6b7280" } as any },
          {
            selector: "edge",
            style: {
              width: 1,
              "line-color": "#475569",
              "target-arrow-color": "#475569",
              "target-arrow-shape": "triangle",
              "curve-style": "bezier",
            } as any,
          },
        ],
        layout: { name: "grid" },
      });
      cyInstanceRef.current = cy;

      cy.on("tap", "node", async (evt: any) => {
        const node = evt.target;
        const data = node.data();
        if (data.nodeType === "file") {
          if (focusedFileIdRef.current === data.id) {
            return; // already focused on this exact file - nothing to do
          }
          // Switching focus to a new file: hide every other file node and clear
          // any entities from a previously-focused file, dedicating the whole
          // canvas to this one file's map. This is what actually fixes the
          // overlap - there's nothing left on screen for the new entities to
          // collide with.
          cy.nodes('[nodeType="file"]').difference(node).style("display", "none");
          cy.nodes('[nodeType="entity"]').remove();
          expandedRef.current = new Set([data.id]);
          focusedFileIdRef.current = data.id;
          setFocusedFilePath(data.filePath);
          await expandFile(cy, data.filePath, data.id);
        } else if (data.nodeType === "entity" && !expandedRef.current.has(data.id)) {
          expandedRef.current.add(data.id);
          await expandEntity(cy, data.entityId, data.id);
        }
      });

      try {
        const res = await fetch(`http://localhost:8000/api/graph/${sessionId}/overview`);
        const json = await res.json();
        if (cancelled) return;
        const files: GraphOverviewFile[] = json.files || [];
        const nodes = files.map((f) => ({
          data: {
            id: `file:${f.file_path}`,
            label: `${f.file_path} (${f.entity_count})`,
            nodeType: "file",
            filePath: f.file_path,
            isTest: f.is_test,
          },
        }));
        cy.add(nodes);
        cy.layout({ name: "grid", fit: true }).run();
        setLoading(false);
      } catch (e) {
        console.error(e);
        if (!cancelled) setError("Failed to load codebase map.");
        setLoading(false);
      }
    }

    init();
    return () => {
      cancelled = true;
      if (cyInstanceRef.current) cyInstanceRef.current.destroy();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId]);

  return (
    <div className="fixed inset-0 bg-black/70 z-50 flex items-center justify-center p-4">
      <div className="bg-slate-900 border border-slate-700 rounded-xl w-full h-full max-w-6xl max-h-[90vh] flex flex-col">
        <div className="flex items-center justify-between p-4 border-b border-slate-800">
          <h2 className="text-white font-semibold flex items-center gap-2">
            <Network className="w-4 h-4" /> Codebase Map
          </h2>
          <button onClick={onClose} className="text-slate-400 hover:text-white">
            <X className="w-5 h-5" />
          </button>
        </div>
        <div className="px-4 py-2 text-xs text-slate-400 border-b border-slate-800 flex items-center justify-between">
          <span>
            {focusedFilePath
              ? `Viewing ${focusedFilePath}. Click a function to reveal its callers and callees.`
              : "Click a file to reveal its functions/classes. Click a function to reveal its callers and callees."}
          </span>
          {focusedFilePath && (
            <button onClick={backToOverview} className="text-indigo-400 hover:text-indigo-300 font-medium whitespace-nowrap ml-4">
              ← Back to all files
            </button>
          )}
        </div>
        <div className="flex-1 relative">
          {loading && (
            <div className="absolute inset-0 flex items-center justify-center text-slate-400 text-sm">
              Loading codebase map...
            </div>
          )}
          {error && (
            <div className="absolute inset-0 flex items-center justify-center text-rose-400 text-sm">{error}</div>
          )}
          <div ref={containerRef} className="w-full h-full" />
        </div>
      </div>
    </div>
  );
}

export default function Home() {
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string>("");
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  
  // States for renaming
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");

  // Ingestion Modal States
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [ingestTab, setIngestTab] = useState<"github" | "file">("github");
  const [repoUrl, setRepoUrl] = useState("");
  const [selectedZip, setSelectedZip] = useState<File | null>(null);
  const [ingesting, setIngesting] = useState(false);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);

  // Interactive codebase map modal
  const [showCodebaseMap, setShowCodebaseMap] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const saved = localStorage.getItem("gitrag_chat_history");
    if (saved) {
      try {
        const parsed: ChatSession[] = JSON.parse(saved);
        if (parsed.length > 0) {
          setSessions(parsed);
          setCurrentSessionId(parsed[0].id);
          return;
        }
      } catch (e) {
        console.error("Failed to parse chat history", e);
      }
    }
    createNewChat();
  }, []);

  useEffect(() => {
    if (sessions.length > 0) {
      localStorage.setItem("gitrag_chat_history", JSON.stringify(sessions));
    }
  }, [sessions]);

  const currentSession = sessions.find((s) => s.id === currentSessionId);
  const messages = currentSession ? currentSession.messages : [];

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading]);

  const createNewChat = () => {
    const newSession: ChatSession = {
      id: Date.now().toString(),
      title: "New Chat",
      messages: [],
      createdAt: Date.now(),
    };
    setSessions((prev) => [newSession, ...prev]);
    setCurrentSessionId(newSession.id);
  };

  const deleteChat = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    const updated = sessions.filter((s) => s.id !== id);
    setSessions(updated);
    if (id === currentSessionId) {
      if (updated.length > 0) {
        setCurrentSessionId(updated[0].id);
      } else {
        createNewChat();
      }
    }
    if (updated.length === 0) {
      localStorage.removeItem("gitrag_chat_history");
    }
    // Delete this chat's linked repo data on the backend too (its Qdrant collection
    // + its session_id-tagged Neo4j nodes) - other chats' data is untouched. Fire
    // without blocking the UI; failures here shouldn't stop the local chat deletion.
    fetch(`http://localhost:8000/api/sessions/${id}`, { method: "DELETE" }).catch(() => {});
  };

  const startRenaming = (session: ChatSession, e: React.MouseEvent) => {
    e.stopPropagation();
    setEditingId(session.id);
    setEditTitle(session.title);
  };

  const saveRename = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setSessions((prev) =>
      prev.map((s) => (s.id === id ? { ...s, title: editTitle || "Untitled Chat" } : s))
    );
    setEditingId(null);
  };

  const cancelRename = (e: React.MouseEvent) => {
    e.stopPropagation();
    setEditingId(null);
  };

  const sendMessage = async () => {
    if (!input.trim() || loading || !currentSessionId) return;

    const userQuery = input.trim();
    setInput("");

    setSessions((prev) =>
      prev.map((s) => {
        if (s.id === currentSessionId) {
          const isDefault = s.title === "New Chat";
          const newTitle = isDefault
            ? userQuery.slice(0, 26) + (userQuery.length > 26 ? "..." : "")
            : s.title;
          return {
            ...s,
            title: newTitle,
            messages: [
              ...s.messages,
              { role: "user", content: userQuery },
              { role: "assistant", content: "" }
            ],
          };
        }
        return s;
      })
    );

    setLoading(true);

    try {
      const response = await fetch("http://localhost:8000/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: currentSessionId, message: userQuery }),
      });

      if (!response.ok) {
        throw new Error(`Server status ${response.status}`);
      }

      if (!response.body) return;

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let assistantReply = "";
      let fetchedCitations: any[] = [];
      let fetchedImpactReport: ImpactReport | undefined = undefined;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value, { stream: true });

        if (chunk.includes("__CITATIONS__:") || chunk.includes("__IMPACT__:")) {
          const parts = chunk.split("\n\n");

          for (const part of parts) {
            if (part.startsWith("__CITATIONS__:")) {
              const jsonStr = part.replace("__CITATIONS__:", "");
              try {
                fetchedCitations = JSON.parse(jsonStr);
              } catch (e) {
                console.error("Error parsing citations", e);
              }
            } else if (part.startsWith("__IMPACT__:")) {
              const jsonStr = part.replace("__IMPACT__:", "");
              try {
                fetchedImpactReport = JSON.parse(jsonStr);
              } catch (e) {
                console.error("Error parsing impact report", e);
              }
            } else {
              assistantReply += part;
            }
          }
        } else {
          assistantReply += chunk;
        }

        setSessions((prev) =>
          prev.map((s) => {
            if (s.id === currentSessionId) {
              const updatedMessages = [...s.messages];
              updatedMessages[updatedMessages.length - 1] = {
                role: "assistant",
                content: assistantReply,
                citations: fetchedCitations,
                impactReport: fetchedImpactReport,
              };
              return { ...s, messages: updatedMessages };
            }
            return s;
          })
        );
      }
    } catch (error) {
      setSessions((prev) =>
        prev.map((s) => {
          if (s.id === currentSessionId) {
            const updatedMessages = [...s.messages];
            updatedMessages[updatedMessages.length - 1] = {
              role: "assistant",
              content: "Error connecting to backend server.",
            };
            return { ...s, messages: updatedMessages };
          }
          return s;
        })
      );
    } finally {
      setLoading(false);
    }
  };

  // Synchronous Handle Code Ingestion (Repository URL or ZIP Upload)
  const handleIngest = async () => {
    setIngesting(true);
    setIngestStatus("Cloning, parsing AST, and indexing... This may take a minute.");

    try {
      let response: Response;

      if (ingestTab === "github") {
        if (!repoUrl.trim()) {
          setIngestStatus("Please enter a valid GitHub repository URL.");
          setIngesting(false);
          return;
        }

        response = await fetch("http://localhost:8000/api/ingest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: currentSessionId,
            repo_url: repoUrl.trim(),
          }),
        });
      } else {
        if (!selectedZip) {
          setIngestStatus("Please select a .zip file.");
          setIngesting(false);
          return;
        }

        const formData = new FormData();
        formData.append("file", selectedZip);
        formData.append("session_id", currentSessionId);

        response = await fetch("http://localhost:8000/api/ingest/zip", {
          method: "POST",
          body: formData,
        });
      }

      const data = await response.json();

      if (response.ok) {
        setIngestStatus("✅ Success: " + (data.message || "Ingestion completed."));
        // Remember which repo is linked to this chat, so the sidebar can show it
        // (matches the same "repo linked to this specific chat" behavior modern
        // LLM apps use for file/context attachments per conversation).
        const repoLabel = ingestTab === "github" ? repoUrl.trim() : selectedZip?.name || "Uploaded repo";
        setSessions((prev) =>
          prev.map((s) => (s.id === currentSessionId ? { ...s, repoLabel } : s))
        );
        setTimeout(() => {
          setIsModalOpen(false);
          setRepoUrl("");
          setSelectedZip(null);
          setIngestStatus(null);
        }, 1500);
      } else {
        setIngestStatus("❌ Error: " + (data.detail || "Ingestion failed."));
      }
    } catch (err: any) {
      setIngestStatus("❌ Failed to connect to ingestion service.");
    } finally {
      setIngesting(false);
    }
  };

  return (
    <div className="flex h-screen bg-[#0E0F12] text-slate-100 font-sans antialiased overflow-hidden">
      {/* SIDEBAR */}
      <aside className="w-72 bg-[#141519] border-r border-slate-800/60 flex flex-col justify-between shrink-0">
        <div className="p-4 flex flex-col h-full overflow-hidden">
          <div className="flex items-center gap-3 px-2 py-3 mb-2">
            <div className="p-2 bg-indigo-600/20 text-indigo-400 rounded-lg border border-indigo-500/30">
              <Code2 className="w-5 h-5" />
            </div>
            <div>
              <h1 className="font-semibold text-sm tracking-wide text-slate-100">GitRAG Copilot</h1>
              <p className="text-[11px] text-slate-400">Enterprise Engine v2.0</p>
            </div>
          </div>

          <button
            onClick={createNewChat}
            className="w-full flex items-center gap-3 px-4 py-3 rounded-xl bg-[#1E2026] hover:bg-[#262931] border border-slate-700/50 text-slate-200 text-sm font-medium transition duration-200 mb-6 group"
          >
            <Plus className="w-4 h-4 text-slate-400 group-hover:text-slate-200" />
            <span>New chat</span>
          </button>

          <div className="px-2 mb-2">
            <span className="text-xs font-semibold text-slate-500 tracking-wider uppercase">
              Recent
            </span>
          </div>

          <div className="flex-1 overflow-y-auto space-y-1 pr-1 custom-scrollbar">
            {sessions.map((session) => {
              const isActive = session.id === currentSessionId;
              const isEditing = editingId === session.id;

              return (
                <div
                  key={session.id}
                  onClick={() => setCurrentSessionId(session.id)}
                  className={`group relative flex items-center justify-between px-3 py-2.5 rounded-lg text-sm cursor-pointer transition-colors ${
                    isActive
                      ? "bg-[#22252E] text-slate-100 font-medium"
                      : "text-slate-400 hover:bg-[#1A1C23] hover:text-slate-200"
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0 pr-2">
                    <MessageSquare className="w-4 h-4 shrink-0 text-slate-500" />
                    {isEditing ? (
                      <input
                        type="text"
                        value={editTitle}
                        onChange={(e) => setEditTitle(e.target.value)}
                        className="bg-slate-800 text-slate-100 px-1.5 py-0.5 rounded text-xs outline-none border border-indigo-500 w-full"
                        autoFocus
                      />
                    ) : (
                      <div className="min-w-0">
                        <span className="truncate block">{session.title}</span>
                        {session.repoLabel && (
                          <span className="truncate block text-[10px] text-slate-500">
                            🔗 {session.repoLabel}
                          </span>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                    {isEditing ? (
                      <>
                        <button
                          onClick={(e) => saveRename(session.id, e)}
                          className="p-1 hover:text-emerald-400 text-slate-400"
                        >
                          <Check className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={cancelRename}
                          className="p-1 hover:text-rose-400 text-slate-400"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </>
                    ) : (
                      <>
                        <button
                          onClick={(e) => startRenaming(session, e)}
                          className="p-1 hover:text-slate-200 text-slate-500"
                          title="Rename"
                        >
                          <Pencil className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={(e) => deleteChat(session.id, e)}
                          className="p-1 hover:text-rose-400 text-slate-500"
                          title="Delete"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="p-4 border-t border-slate-800/60 flex items-center gap-3">
          <div className="w-8 h-8 rounded-full bg-slate-700 flex items-center justify-center font-medium text-xs">
            D
          </div>
          <div className="text-xs truncate">
            <p className="font-medium text-slate-200">Digvijay Mahore</p>
            <p className="text-slate-500 text-[10px]">FastAPI + Qdrant Active</p>
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT AREA */}
      <main className="flex-1 flex flex-col h-full bg-[#0E0F12]">
        <header className="px-8 py-4 border-b border-slate-800/40 flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs text-slate-400 bg-[#16181E] px-3 py-1.5 rounded-lg border border-slate-800">
            <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
            <span>Model: OpenAI / GPT-OSS-120B via Groq LPU</span>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowCodebaseMap(true)}
              disabled={!currentSession?.repoLabel}
              title={currentSession?.repoLabel ? "Explore the codebase map" : "Ingest a repo first"}
              className="flex items-center gap-2 text-xs font-medium bg-slate-800 hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed text-slate-200 px-3 py-1.5 rounded-lg transition"
            >
              <Network className="w-3.5 h-3.5" />
              <span>Codebase Map</span>
            </button>
            <button
              onClick={() => setIsModalOpen(true)}
              className="flex items-center gap-2 text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white px-3 py-1.5 rounded-lg transition"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Ingest Code</span>
            </button>
          </div>
        </header>

        {showCodebaseMap && currentSessionId && (
          <CodebaseMapModal sessionId={currentSessionId} onClose={() => setShowCodebaseMap(false)} />
        )}

        {/* Chat Stream Window */}
        <div className="flex-1 overflow-y-auto px-4 md:px-24 py-8 space-y-6">
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center space-y-4 max-w-lg mx-auto">
              <div className="p-4 bg-indigo-600/10 text-indigo-400 rounded-2xl border border-indigo-500/20">
                <Code2 className="w-10 h-10" />
              </div>
              <h2 className="text-2xl font-semibold text-slate-200">
                How can I assist with your codebase today?
              </h2>
              <p className="text-sm text-slate-400 leading-relaxed">
                Paste a GitHub link, upload project files as a .zip, or ask open-ended architectural and debugging questions naturally.
              </p>
            </div>
          ) : (
            messages.map((msg, index) => (
              <div
                key={index}
                className={`flex gap-4 max-w-3xl mx-auto ${
                  msg.role === "user" ? "justify-end" : "justify-start"
                }`}
              >
                {msg.role === "assistant" && (
                  <div className="w-8 h-8 rounded-lg bg-indigo-600/20 text-indigo-400 flex items-center justify-center border border-indigo-500/30 shrink-0">
                    <Bot className="w-4 h-4" />
                  </div>
                )}
                
                <div
                  className={`px-4 py-3 rounded-2xl text-sm leading-relaxed max-w-[85%] ${
                    msg.role === "user"
                      ? "bg-indigo-600 text-white rounded-tr-sm whitespace-pre-wrap"
                      : "bg-[#181A20] text-slate-200 border border-slate-800 rounded-tl-sm"
                  }`}
                >
                  {msg.role === "user" ? (
                    msg.content
                  ) : (
                    <ReactMarkdown
                      remarkPlugins={[remarkGfm]}
                      components={{
                        code({ node, inline, className, children, ...props }: any) {
                          const match = /language-(\w+)/.exec(className || "");
                          return !inline && match ? (
                            <SyntaxHighlighter
                              style={vscDarkPlus}
                              language={match[1]}
                              PreTag="div"
                              className="rounded-lg my-2 border border-slate-800 text-xs"
                              {...props}
                            >
                              {String(children).replace(/\n$/, "")}
                            </SyntaxHighlighter>
                          ) : (
                            <code className="bg-slate-800 text-indigo-300 px-1.5 py-0.5 rounded text-xs" {...props}>
                              {children}
                            </code>
                          );
                        },
                      }}
                    >
                      {msg.content}
                    </ReactMarkdown>
                  )}

                  {msg.role === "assistant" && msg.impactReport && (
                    <ImpactDiagram report={msg.impactReport} />
                  )}
                </div>

                {msg.role === "user" && (
                  <div className="w-8 h-8 rounded-lg bg-slate-700 text-slate-200 flex items-center justify-center shrink-0">
                    <User className="w-4 h-4" />
                  </div>
                )}
              </div>
            ))
          )}

          {loading && messages[messages.length - 1]?.content === "" && (
            <div className="flex gap-4 max-w-3xl mx-auto justify-start">
              <div className="w-8 h-8 rounded-lg bg-indigo-600/20 text-indigo-400 flex items-center justify-center border border-indigo-500/30 shrink-0">
                <Bot className="w-4 h-4" />
              </div>
              <div className="px-4 py-3 rounded-2xl bg-[#181A20] text-slate-400 border border-slate-800 rounded-tl-sm text-sm flex items-center gap-2">
                <RefreshCw className="w-4 h-4 animate-spin text-indigo-400" />
                <span>Generating response...</span>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Input Dock */}
        <div className="p-4 md:px-24 mb-2">
          <div className="max-w-3xl mx-auto bg-[#16181E] border border-slate-800 focus-within:border-indigo-500/50 rounded-2xl p-2 flex items-center gap-2 transition duration-200 shadow-xl">
            <button 
              onClick={() => setIsModalOpen(true)}
              className="p-2 text-slate-400 hover:text-slate-200 rounded-lg hover:bg-slate-800/50 transition"
              title="Ingest Repository or Zip File"
            >
              <Paperclip className="w-5 h-5" />
            </button>

            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
              placeholder="Ask anything about your codebase..."
              className="flex-1 bg-transparent text-slate-100 placeholder-slate-500 text-sm outline-none resize-none px-2 py-1 max-h-32"
            />

            <button
              onClick={sendMessage}
              disabled={loading || !input.trim()}
              className="p-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-800 disabled:text-slate-600 text-white rounded-xl transition duration-200 shrink-0"
            >
              <Send className="w-4 h-4" />
            </button>
          </div>
        </div>
      </main>

      {/* INGESTION MODAL */}
      {isModalOpen && (
        <div className="fixed inset-0 bg-black/70 backdrop-blur-sm flex items-center justify-center z-50 p-4">
          <div className="bg-[#16181E] border border-slate-800 rounded-2xl w-full max-w-md overflow-hidden shadow-2xl">
            {/* Modal Header */}
            <div className="p-4 border-b border-slate-800 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Upload className="w-4 h-4 text-indigo-400" />
                <span>Ingest Code Source</span>
              </div>
              <button
                onClick={() => !ingesting && setIsModalOpen(false)}
                className="text-slate-400 hover:text-slate-200 p-1 disabled:opacity-50"
                disabled={ingesting}
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Modal Tabs */}
            <div className="flex border-b border-slate-800">
              <button
                onClick={() => !ingesting && setIngestTab("github")}
                disabled={ingesting}
                className={`flex-1 py-2.5 text-xs font-medium flex items-center justify-center gap-2 transition ${
                  ingestTab === "github"
                    ? "border-b-2 border-indigo-500 text-indigo-400 bg-indigo-500/5"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Github className="w-4 h-4" />
                <span>GitHub Repository</span>
              </button>
              <button
                onClick={() => !ingesting && setIngestTab("file")}
                disabled={ingesting}
                className={`flex-1 py-2.5 text-xs font-medium flex items-center justify-center gap-2 transition ${
                  ingestTab === "file"
                    ? "border-b-2 border-indigo-500 text-indigo-400 bg-indigo-500/5"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Upload className="w-4 h-4" />
                <span>Local Zip Archive</span>
              </button>
            </div>

            {/* Modal Content */}
            <div className="p-5 space-y-4">
              {ingestTab === "github" ? (
                <div>
                  <label className="text-xs font-medium text-slate-400 block mb-2">
                    Repository URL
                  </label>
                  <div className="flex items-center gap-2 bg-[#0E0F12] border border-slate-800 rounded-xl px-3 py-2 focus-within:border-indigo-500">
                    <LinkIcon className="w-4 h-4 text-slate-500" />
                    <input
                      type="url"
                      placeholder="https://github.com/user/repository.git"
                      value={repoUrl}
                      onChange={(e) => setRepoUrl(e.target.value)}
                      disabled={ingesting}
                      className="bg-transparent text-sm text-slate-100 outline-none w-full placeholder-slate-600 disabled:opacity-50"
                    />
                  </div>
                </div>
              ) : (
                <div>
                  <label className="text-xs font-medium text-slate-400 block mb-2">
                    Select .zip Code Archive
                  </label>
                  <input
                    type="file"
                    accept=".zip"
                    disabled={ingesting}
                    onChange={(e) => setSelectedZip(e.target.files?.[0] || null)}
                    className="w-full text-xs text-slate-400 file:mr-4 file:py-2 file:px-4 file:rounded-xl file:border-0 file:text-xs file:font-semibold file:bg-indigo-600/20 file:text-indigo-400 hover:file:bg-indigo-600/30 cursor-pointer disabled:opacity-50"
                  />
                </div>
              )}

              {ingestStatus && (
                <div className="flex items-center gap-2 text-xs text-indigo-400 bg-indigo-950/40 p-2.5 rounded-lg border border-indigo-500/20">
                  {ingesting && <RefreshCw className="w-3.5 h-3.5 animate-spin shrink-0 text-indigo-400" />}
                  <span>{ingestStatus}</span>
                </div>
              )}
            </div>

            {/* Modal Footer */}
            <div className="p-4 border-t border-slate-800 flex justify-end gap-2 bg-[#121317]">
              <button
                onClick={() => setIsModalOpen(false)}
                disabled={ingesting}
                className="px-4 py-2 text-xs font-medium text-slate-400 hover:text-slate-200 transition disabled:opacity-50"
              >
                Cancel
              </button>
              <button
                onClick={handleIngest}
                disabled={ingesting}
                className="px-4 py-2 text-xs font-medium bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl disabled:bg-slate-800 disabled:text-slate-600 transition flex items-center gap-2"
              >
                {ingesting && <RefreshCw className="w-3.5 h-3.5 animate-spin" />}
                <span>{ingesting ? "Ingesting..." : "Start Ingestion"}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}