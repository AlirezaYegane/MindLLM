"use client";

import { useEffect, useState, useRef } from "react";
import { getRun, getMetrics, getSamples, getStreamUrl, startEval, getJobStreamUrl, RunDetail, MetricsResponse, SamplesResponse, SampleItem, RunSummary } from "@/lib/api";
import MQHeader from "@/components/MQHeader";
import Link from "next/link";
import { ArrowLeft, RefreshCw, Terminal, Activity, FileText, PlayCircle, X, SplitSquareHorizontal } from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer } from "recharts";

import { useParams } from "next/navigation";

export default function RunDetailPage() {
    const params = useParams();
    const run_id = String(params?.run_id ?? "");

    console.log("RunDetailPage initializing for run_id:", run_id);
    const [run, setRun] = useState<RunDetail | null>(null);
    const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
    const [samples, setSamples] = useState<SamplesResponse | null>(null);
    const [selectedSample, setSelectedSample] = useState<SampleItem | null>(null);

    const [error, setError] = useState<string | null>(null);

    const [logs, setLogs] = useState<{ ts: string, level: string, message: string }[]>([]);
    const [progress, setProgress] = useState<{ stage: string, current: number, total: number } | null>(null);
    const [streamStatus, setStreamStatus] = useState<string>("connecting");
    const logsEndRef = useRef<HTMLDivElement>(null);

    // Eval Job State
    const [showEvalModal, setShowEvalModal] = useState(false);
    const [evalTask, setEvalTask] = useState<string>("captioning");
    const [evalSplit, setEvalSplit] = useState<string>("val");
    const [evalMaxSamples, setEvalMaxSamples] = useState<number>(200);
    const [evalMode, setEvalMode] = useState<string>("dataset");
    const [evalDatasetRoot, setEvalDatasetRoot] = useState<string>("");
    const [evalDatasetId, setEvalDatasetId] = useState<string>("coco-caption");
    const [activeJobId, setActiveJobId] = useState<string | null>(null);
    const [completedEvalRunId, setCompletedEvalRunId] = useState<string | null>(null);
    const [jobStreamStatus, setJobStreamStatus] = useState<string>("");
    const [jobLogs, setJobLogs] = useState<{ ts: string, level: string, message: string }[]>([]);
    const [jobProgress, setJobProgress] = useState<{ stage: string, current: number, total: number } | null>(null);
    const jobLogsEndRef = useRef<HTMLDivElement>(null);

    // Compare State
    const [showCompareModal, setShowCompareModal] = useState(false);
    const [allRuns, setAllRuns] = useState<RunSummary[]>([]);
    const [compareTargetId, setCompareTargetId] = useState<string>("");
    const [compareMetrics, setCompareMetrics] = useState<MetricsResponse | null>(null);
    const [compareSamples, setCompareSamples] = useState<SamplesResponse | null>(null);
    const [compareLoading, setCompareLoading] = useState(false);

    useEffect(() => {
        import("@/lib/api").then((api) => {
            api.getRuns().then(res => {
                setAllRuns(res.runs.filter((r) => r.run_id !== run_id));
            }).catch(console.error);
        });
    }, [run_id]);

    useEffect(() => {
        if (!compareTargetId) {
            setCompareMetrics(null);
            setCompareSamples(null);
            return;
        }
        setCompareLoading(true);
        Promise.all([
            getMetrics(compareTargetId).catch(() => null),
            getSamples(compareTargetId, 1, 20).catch(() => null)
        ]).then(([m, s]) => {
            setCompareMetrics(m);
            setCompareSamples(s);
            setCompareLoading(false);
        });
    }, [compareTargetId]);

    useEffect(() => {
        if (!run_id) return;

        setError(null);

        // Fetch initial data
        Promise.all([
            getRun(run_id).catch(err => {
                console.error(`Failed to fetch run detail for ${run_id}:`, err);
                throw new Error("Failed to load run details. Check API / CORS / base URL.");
            }),
            getMetrics(run_id).catch(err => {
                console.error(`Failed to fetch metrics for ${run_id}:`, err);
                return null;
            }),
            getSamples(run_id).catch(err => {
                console.error(`Failed to fetch samples for ${run_id}:`, err);
                return null;
            })
        ]).then(([r, m, s]) => {
            setRun(r);
            setMetrics(m);
            setSamples(s);
        }).catch(err => {
            setError(err.message || "Failed to load run. Check API / CORS / base URL.");
        });

        // Setup SSE EventSource
        const es = new EventSource(getStreamUrl(run_id));

        es.addEventListener("log", (e) => {
            const data = JSON.parse(e.data);
            setLogs(prev => [...prev, data]);
            logsEndRef.current?.scrollIntoView({ behavior: "smooth" });
        });

        es.addEventListener("progress", (e) => {
            setProgress(JSON.parse(e.data));
        });

        es.addEventListener("status", (e) => {
            const data = JSON.parse(e.data);
            setStreamStatus(data.status);
            if (data.status === "done" || data.status === "failed") {
                es.close();
            }
        });

        es.onerror = () => {
            setStreamStatus("error");
            es.close();
        };

        return () => es.close();
    }, [run_id]);

    useEffect(() => {
        if (!activeJobId) return;

        const es = new EventSource(getJobStreamUrl(activeJobId));

        es.addEventListener("log", (e) => {
            const data = JSON.parse(e.data);
            setJobLogs(prev => [...prev, data]);
            jobLogsEndRef.current?.scrollIntoView({ behavior: "smooth" });
        });

        es.addEventListener("progress", (e) => {
            setJobProgress(JSON.parse(e.data));
        });

        es.addEventListener("status", (e) => {
            const data = JSON.parse(e.data);
            setJobStreamStatus(data.status);
            if (data.status === "done" || data.status === "failed") {
                es.close();
                if (data.status === "done") {
                    // Try to extract the eval run id from the last successful log or from a state if we had it
                    // The POST request gives us the ID initially though, so we already have it mounted potentially
                }
            }
        });

        es.onerror = () => {
            setJobStreamStatus("error");
            es.close();
        };

        return () => es.close();
    }, [activeJobId]);

    const handleRunEvalSubmit = async () => {
        try {
            setJobLogs([]);
            setJobProgress(null);
            setJobStreamStatus("starting");
            setCompletedEvalRunId(null);

            const req = {
                base_run_id: run_id,
                task: evalTask,
                split: evalSplit,
                max_samples: evalMaxSamples,
                dataset_id: evalDatasetId,
                eval_mode: evalMode,
                ...(evalMode === "dataset" && evalDatasetRoot.trim() ? { dataset_root: evalDatasetRoot.trim() } : {})
            };
            const res = await startEval(req);
            setCompletedEvalRunId(res.eval_run_id);
            setActiveJobId(res.job_id);
        } catch (err) {
            console.error(err);
            setJobStreamStatus("failed to start");
        }
    };

    if (error || !run_id) {
        return (
            <div className="min-h-screen bg-gray-50 flex flex-col font-sans">
                <MQHeader />
                <main className="flex-1 flex items-center justify-center p-6">
                    <div className="bg-white p-8 rounded-xl shadow-sm border border-red-100 max-w-md w-full text-center">
                        <Activity className="w-12 h-12 text-mq-red mx-auto mb-4 opacity-50" />
                        <h2 className="text-xl font-bold text-gray-800 mb-2">Error Loading Run</h2>
                        <p className="text-red-600 text-sm bg-red-50 p-3 rounded">{error || "Invalid Run ID"}</p>
                        <Link href="/runs" className="mt-6 inline-flex items-center justify-center px-4 py-2 border border-transparent text-sm font-medium rounded-md text-white bg-mq-charcoal hover:bg-gray-800 transition-colors">
                            Return to Registry
                        </Link>
                    </div>
                </main>
            </div>
        );
    }

    if (!run) {
        return (
            <div className="min-h-screen bg-gray-50 flex flex-col font-sans">
                <MQHeader />
                <main className="flex-1 flex items-center justify-center">
                    <div className="text-center">
                        <RefreshCw className="w-10 h-10 animate-spin text-mq-red mx-auto mb-4" />
                        <p className="text-gray-500">Loading run {run_id}...</p>
                    </div>
                </main>
            </div>
        );
    }

    const finalMetricsData = metrics?.final ? Object.entries(metrics.final).map(([k, v]) => ({ name: k, value: v })) : [];

    return (
        <div className="min-h-screen bg-gray-50 flex flex-col font-sans">
            <MQHeader />

            <main className="flex-1 max-w-7xl w-full mx-auto p-6 md:p-8 space-y-6">

                {/* Header */}
                <div>
                    <div className="flex items-center justify-between mb-4">
                        <Link href="/runs" className="inline-flex items-center text-sm font-medium text-gray-500 hover:text-mq-red transition-colors">
                            <ArrowLeft className="w-4 h-4 mr-1" /> Back to Registry
                        </Link>
                        {run.run.status === 'done' && (
                            <div className="flex items-center gap-2">
                                <button
                                    onClick={() => setShowCompareModal(true)}
                                    className="inline-flex items-center gap-2 px-4 py-2 bg-white border border-gray-300 hover:bg-gray-50 text-gray-700 text-sm font-medium rounded-md shadow-sm transition-colors"
                                >
                                    <SplitSquareHorizontal className="w-4 h-4" /> Compare
                                </button>
                                {run.run.kind !== 'eval' && (
                                    <button
                                        onClick={() => setShowEvalModal(true)}
                                        className="inline-flex items-center gap-2 px-4 py-2 bg-mq-red hover:bg-[#8A1525] text-white text-sm font-medium rounded-md shadow-sm transition-colors"
                                    >
                                        <PlayCircle className="w-4 h-4" /> Run Evaluation
                                    </button>
                                )}
                            </div>
                        )}
                    </div>
                    <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
                        <div>
                            <h1 className="text-3xl font-bold text-mq-charcoal tracking-tight flex items-center gap-3">
                                <FileText className="w-8 h-8 text-mq-red" />
                                Run Details
                            </h1>
                            <p className="text-gray-500 mt-1 font-mono text-sm">{run.run.run_id}</p>
                        </div>
                        <div className="flex items-center gap-3">
                            {run.run.kind && (
                                <span className="inline-flex items-center px-3 py-1 rounded-full text-sm font-bold bg-blue-100 text-blue-800 border border-blue-200">
                                    {run.run.kind.toUpperCase()}
                                </span>
                            )}
                            <span className={`inline-flex items-center px-3 py-1 rounded-full text-sm font-semibold shadow-sm ${run.run.status === 'done' ? 'bg-green-100 text-green-800 border border-green-200' :
                                run.run.status === 'running' ? 'bg-yellow-100 text-yellow-800 border border-yellow-200' :
                                    'bg-red-100 text-red-800 border border-red-200'
                                }`}>
                                {run.run.status.toUpperCase()}
                            </span>
                            <span className="text-sm text-gray-400 font-mono">{new Date(run.run.created_at).toLocaleString()}</span>
                        </div>
                    </div>
                </div>

                {/* Top Cards Row */}
                <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
                    <Card title="Task" value={run.run.task || "N/A"} />
                    <Card title="Dataset" value={run.run.dataset || "N/A"} />
                    <Card title="Subject" value={run.run.subject || "N/A"} />
                    <Card title="Mode" value={run.run.mode?.replace('fmri_', '') || "N/A"} className="capitalize" />
                    <Card title="Seed" value={run.pipeline.seed !== null ? String(run.pipeline.seed) : "N/A"} />
                </div>

                {/* Middle Row: Charts & Logs */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

                    {/* Charts Area */}
                    <div className="lg:col-span-2 space-y-6">
                        <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-6 h-[350px] flex flex-col">
                            <h3 className="text-lg font-bold text-mq-charcoal mb-4 flex items-center gap-2">
                                <Activity className="w-5 h-5 text-gray-400" />
                                Final Metrics
                            </h3>
                            {metrics?.warning && (
                                <div className="mb-4 p-3 bg-yellow-50 border border-yellow-200 text-yellow-800 text-xs rounded shadow-sm">
                                    <span className="font-bold mr-1">Warning:</span>
                                    {metrics.warning}
                                </div>
                            )}
                            {finalMetricsData.length > 0 ? (
                                <div className="flex-1 min-h-0">
                                    <ResponsiveContainer width="100%" height="100%">
                                        <BarChart data={finalMetricsData} layout="vertical" margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                                            <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#E5E7EB" />
                                            <XAxis type="number" stroke="#9CA3AF" fontSize={12} />
                                            <YAxis dataKey="name" type="category" width={100} stroke="#4B5563" fontSize={12} fontWeight={500} />
                                            <RechartsTooltip cursor={{ fill: 'transparent' }} contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }} />
                                            <Bar dataKey="value" fill="#A6192E" radius={[0, 4, 4, 0]} barSize={24} />
                                        </BarChart>
                                    </ResponsiveContainer>
                                </div>
                            ) : (
                                <div className="flex-1 flex items-center justify-center text-gray-400 border-2 border-dashed border-gray-100 rounded-lg">
                                    No final metrics available
                                </div>
                            )}
                        </div>
                    </div>

                    {/* Logs Terminal Area */}
                    <div className="bg-[#1E1E1E] rounded-xl shadow-lg border border-gray-800 flex flex-col overflow-hidden h-[350px]">
                        <div className="bg-[#2D2D2D] px-4 py-2 flex items-center justify-between border-b border-black/50">
                            <div className="flex items-center gap-2 text-gray-300 text-xs font-mono font-bold tracking-wider">
                                <Terminal className="w-4 h-4" />
                                LIVE LOGS
                            </div>
                            <div className="flex items-center gap-2">
                                {streamStatus === 'running' || streamStatus === 'connecting' ? (
                                    <span className="flex h-2 w-2 relative">
                                        <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-green-400 opacity-75"></span>
                                        <span className="relative inline-flex rounded-full h-2 w-2 bg-green-500"></span>
                                    </span>
                                ) : (
                                    <span className="h-2 w-2 rounded-full bg-gray-500"></span>
                                )}
                                <span className="text-[10px] text-gray-400 uppercase">{streamStatus}</span>
                            </div>
                        </div>

                        <div className="flex-1 overflow-y-auto p-4 space-y-1 font-mono text-[11px] leading-relaxed">
                            {logs.map((log, i) => (
                                <div key={i} className="flex gap-3 hover:bg-white/5 px-1 -mx-1 rounded transition-colors">
                                    <span className="text-gray-500 shrink-0 select-none">[{log.ts}]</span>
                                    <span className={`
                    ${log.level === 'error' ? 'text-red-400' : ''}
                    ${log.level === 'warn' ? 'text-yellow-400' : ''}
                    ${log.level === 'success' ? 'text-green-400' : 'text-gray-300'}
                    break-all
                  `}>
                                        {log.message}
                                    </span>
                                </div>
                            ))}
                            <div ref={logsEndRef} />
                        </div>

                        {progress && streamStatus !== 'done' && (
                            <div className="bg-blue-900/30 border-t border-blue-800/50 p-3">
                                <div className="flex justify-between text-xs font-mono text-blue-200 mb-2 drop-shadow">
                                    <span className="uppercase tracking-wider font-bold">{progress.stage}</span>
                                    <span>{progress.current} / {progress.total}</span>
                                </div>
                                <div className="h-1.5 w-full bg-black/50 rounded-full overflow-hidden">
                                    <div
                                        className="h-full bg-blue-500 rounded-full transition-all duration-300 ease-out"
                                        style={{ width: `${(progress.current / progress.total) * 100}%` }}
                                    />
                                </div>
                            </div>
                        )}
                    </div>
                </div>

                {/* Qualitative Samples Area */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-6 flex flex-col max-h-[600px]">
                        <h3 className="text-lg font-bold text-mq-charcoal mb-4">Qualitative Outputs</h3>

                        {samples?.items && samples.items.length > 0 ? (
                            <div className="flex-1 overflow-y-auto pr-2 space-y-4">
                                {samples.items.map((sample, i) => {
                                    const isSelected = selectedSample === sample;
                                    return (
                                        <div
                                            key={i}
                                            onClick={() => setSelectedSample(sample)}
                                            className={`bg-gray-50 border rounded-lg p-4 font-serif relative group cursor-pointer transition-colors ${isSelected ? 'border-mq-red bg-red-50/30 shadow-sm' : 'border-gray-100 hover:border-mq-red/30'}`}
                                        >
                                            <div className="absolute top-2 right-2 text-[10px] font-mono text-gray-400 font-bold bg-white px-2 py-0.5 rounded shadow-sm border border-gray-100">
                                                {sample.stimulus_id}
                                            </div>
                                            {sample.instruction && (
                                                <div className="mb-3 text-sm text-gray-500"><span className="font-bold text-gray-700 font-sans mr-2 text-xs uppercase tracking-wide">Instruct:</span> {sample.instruction}</div>
                                            )}
                                            <div className="text-lg text-mq-charcoal font-medium leading-relaxed my-2">&quot;{sample.prediction}&quot;</div>
                                            {sample.reference && (
                                                <div className="mt-3 text-sm text-gray-500 border-t border-gray-200 pt-2"><span className="font-bold text-gray-700 font-sans mr-2 text-xs uppercase tracking-wide">Ground Truth:</span> {sample.reference}</div>
                                            )}
                                            {sample.confidence !== null && (
                                                <div className="mt-2 text-xs text-gray-400 font-mono">Conf: {sample.confidence.toFixed(2)}</div>
                                            )}
                                        </div>
                                    );
                                })}
                            </div>
                        ) : (
                            <div className="text-center py-12 text-gray-400 border-2 border-dashed border-gray-100 rounded-lg">
                                No qualitative samples exported for this run.
                            </div>
                        )}
                    </div>

                    {/* Explainability Studio */}
                    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-6 flex flex-col">
                        <h3 className="text-lg font-bold text-mq-charcoal mb-4">Explainability</h3>
                        <div className="flex-1 relative">
                            {!selectedSample ? (
                                <div className="absolute inset-0 flex flex-col items-center justify-center text-gray-400 border-2 border-dashed border-gray-100 rounded-lg p-8 text-center bg-gray-50/50">
                                    <Activity className="w-8 h-8 mb-3 text-gray-300" />
                                    <p>Select a sample from the list to view region attribution and explainability metrics.</p>
                                </div>
                            ) : selectedSample.explainability && selectedSample.explainability.regions_topk ? (
                                <div className="h-full flex flex-col">
                                    <div className="flex-1 min-h-[300px]">
                                        <ResponsiveContainer width="100%" height="100%">
                                            <BarChart
                                                data={[...selectedSample.explainability.regions_topk].sort((a, b) => b.score - a.score)}
                                                layout="vertical"
                                                margin={{ top: 5, right: 30, left: 100, bottom: 5 }}
                                            >
                                                <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#E5E7EB" />
                                                <XAxis type="number" stroke="#9CA3AF" fontSize={12} domain={[0, 'auto']} />
                                                <YAxis dataKey="region" type="category" width={140} stroke="#4B5563" fontSize={11} fontWeight={500} interval={0}
                                                    tickFormatter={(value) => value.length > 20 ? value.substring(0, 20) + '...' : value}
                                                />
                                                <RechartsTooltip
                                                    cursor={{ fill: 'transparent' }}
                                                    contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)', fontSize: '12px' }}
                                                    formatter={(value: any) => [Number(value).toFixed(3), 'Score']}
                                                />
                                                <Bar dataKey="score" fill="#A6192E" radius={[0, 4, 4, 0]} barSize={20} />
                                            </BarChart>
                                        </ResponsiveContainer>
                                    </div>
                                    <div className="mt-6 pt-4 border-t border-gray-100 text-xs text-gray-500 italic text-center">
                                        Region attribution is derived from the fMRI encoder&apos;s top-k contributions (session-level).
                                    </div>
                                </div>
                            ) : (
                                <div className="absolute inset-0 flex items-center justify-center text-gray-400 border-2 border-dashed border-gray-100 rounded-lg bg-gray-50/50">
                                    Explainability not available for this sample.
                                </div>
                            )}
                        </div>
                    </div>
                </div>

                {/* Eval Modal */}
                {showEvalModal && (
                    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/50 backdrop-blur-sm">
                        <div className="bg-white rounded-xl shadow-2xl max-w-2xl w-full flex flex-col overflow-hidden border border-gray-200">
                            <div className="px-6 py-4 border-b border-gray-100 flex items-center justify-between bg-gray-50/50">
                                <h2 className="text-xl font-bold text-gray-800 flex items-center gap-2">
                                    <PlayCircle className="w-5 h-5 text-mq-red" />
                                    Launch Evaluation Job
                                </h2>
                                {!activeJobId || jobStreamStatus === "done" ? (
                                    <button onClick={() => setShowEvalModal(false)} className="text-gray-400 hover:text-gray-600 transition-colors">
                                        <X className="w-6 h-6" />
                                    </button>
                                ) : null}
                            </div>

                            <div className="p-6">
                                {!activeJobId || jobStreamStatus === "" ? (
                                    <div className="space-y-5">
                                        <div className="grid grid-cols-2 gap-4">
                                            <div>
                                                <label className="block text-sm font-medium text-gray-700 mb-1">Eval Mode</label>
                                                <select
                                                    value={evalMode}
                                                    onChange={e => setEvalMode(e.target.value)}
                                                    className="w-full border-gray-300 rounded-md shadow-sm focus:ring-mq-red focus:border-mq-red sm:text-sm p-2 bg-white border"
                                                >
                                                    <option value="session">Session (Quick)</option>
                                                    <option value="dataset">Dataset (Paper-grade)</option>
                                                </select>
                                            </div>
                                            <div>
                                                <label className="block text-sm font-medium text-gray-700 mb-1">Task Type</label>
                                                <select
                                                    value={evalTask}
                                                    onChange={e => setEvalTask(e.target.value)}
                                                    className="w-full border-gray-300 rounded-md shadow-sm focus:ring-mq-red focus:border-mq-red sm:text-sm p-2 bg-white border"
                                                >
                                                    <option value="captioning">Captioning (BLEU, CIDEr, etc)</option>
                                                    <option value="qa">QA / VQA (Accuracy)</option>
                                                </select>
                                            </div>
                                            <div>
                                                <label className="block text-sm font-medium text-gray-700 mb-1">Dataset Split</label>
                                                <select
                                                    value={evalSplit}
                                                    onChange={e => setEvalSplit(e.target.value)}
                                                    className="w-full border-gray-300 rounded-md shadow-sm focus:ring-mq-red focus:border-mq-red sm:text-sm p-2 bg-white border"
                                                >
                                                    <option value="val">Validation Split</option>
                                                    <option value="test">Test Split</option>
                                                </select>
                                            </div>
                                        </div>
                                        <div className="grid grid-cols-2 gap-4">
                                            <div>
                                                <label className="block text-sm font-medium text-gray-700 mb-1">Dataset</label>
                                                <select
                                                    value={evalDatasetId}
                                                    onChange={e => setEvalDatasetId(e.target.value)}
                                                    className="w-full border-gray-300 rounded-md shadow-sm focus:ring-mq-red focus:border-mq-red sm:text-sm p-2 bg-white border"
                                                >
                                                    <option value="coco-caption">COCO Captions</option>
                                                    <option value="vqav2">VQAv2</option>
                                                    <option value="bit-qa">BIT Basic QA</option>
                                                </select>
                                            </div>
                                            {evalMode === "dataset" && (
                                                <div className="col-span-2">
                                                    <label className="block text-sm font-medium text-gray-700 mb-1">Dataset Root Path (Optional)</label>
                                                    <input
                                                        type="text"
                                                        value={evalDatasetRoot}
                                                        onChange={e => setEvalDatasetRoot(e.target.value)}
                                                        className="w-full border-gray-300 rounded-md shadow-sm focus:ring-mq-red focus:border-mq-red sm:text-sm p-2 bg-white border"
                                                        placeholder="Auto-discovered if blank..."
                                                    />
                                                </div>
                                            )}
                                            <div>
                                                <label className="block text-sm font-medium text-gray-700 mb-1">Max Samples</label>
                                                <input
                                                    type="number"
                                                    value={evalMaxSamples}
                                                    onChange={e => setEvalMaxSamples(parseInt(e.target.value) || 200)}
                                                    className="w-full border-gray-300 rounded-md shadow-sm focus:ring-mq-red focus:border-mq-red sm:text-sm p-2 bg-white border"
                                                    placeholder="e.g. 200"
                                                />
                                                <p className="mt-1 text-xs text-gray-500">Limit samples for rapid tests.</p>
                                            </div>
                                        </div>

                                        <div className="flex justify-end pt-4 border-t border-gray-100">
                                            <button
                                                onClick={() => setShowEvalModal(false)}
                                                className="px-4 py-2 text-sm font-medium text-gray-700 bg-white border border-gray-300 rounded-md shadow-sm hover:bg-gray-50 mr-3"
                                            >
                                                Cancel
                                            </button>
                                            <button
                                                onClick={handleRunEvalSubmit}
                                                className="px-4 py-2 text-sm font-medium text-white bg-mq-red border border-transparent rounded-md shadow-sm hover:bg-[#8A1525]"
                                            >
                                                Start Compute
                                            </button>
                                        </div>
                                    </div>
                                ) : (
                                    <div className="space-y-4">
                                        {/* Progress Modal Body */}
                                        <div className="bg-[#1E1E1E] rounded-xl shadow-inner border border-gray-800 flex flex-col overflow-hidden h-[250px]">
                                            <div className="bg-[#2D2D2D] px-4 py-2 flex items-center justify-between border-b border-black/50">
                                                <div className="flex items-center gap-2 text-gray-300 text-xs font-mono font-bold tracking-wider">
                                                    <Terminal className="w-4 h-4" />
                                                    EVAL JOB LOGS
                                                </div>
                                                <div className="flex items-center gap-2">
                                                    {jobStreamStatus === 'running' || jobStreamStatus === 'starting' ? (
                                                        <span className="flex h-2 w-2 relative">
                                                            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-blue-400 opacity-75"></span>
                                                            <span className="relative inline-flex rounded-full h-2 w-2 bg-blue-500"></span>
                                                        </span>
                                                    ) : (
                                                        <span className="h-2 w-2 rounded-full bg-gray-500"></span>
                                                    )}
                                                    <span className="text-[10px] text-gray-400 uppercase">{jobStreamStatus}</span>
                                                </div>
                                            </div>

                                            <div className="flex-1 overflow-y-auto p-4 space-y-1 font-mono text-[11px] leading-relaxed">
                                                {jobLogs.map((log, i) => (
                                                    <div key={i} className="flex gap-3 hover:bg-white/5 px-1 -mx-1 rounded transition-colors">
                                                        <span className="text-gray-500 shrink-0 select-none">[{log.ts}]</span>
                                                        <span className={`
                                                            ${log.level === 'error' ? 'text-red-400' : ''}
                                                            ${log.level === 'warn' ? 'text-yellow-400' : ''}
                                                            ${log.level === 'success' ? 'text-green-400' : 'text-gray-300'}
                                                            break-all
                                                        `}>
                                                            {log.message}
                                                        </span>
                                                    </div>
                                                ))}
                                                <div ref={jobLogsEndRef} />
                                            </div>

                                            {jobProgress && jobStreamStatus !== 'done' && (
                                                <div className="bg-blue-900/30 border-t border-blue-800/50 p-3">
                                                    <div className="flex justify-between text-xs font-mono text-blue-200 mb-2 drop-shadow">
                                                        <span className="uppercase tracking-wider font-bold">{jobProgress.stage}</span>
                                                        <span>{jobProgress.current} / {jobProgress.total}</span>
                                                    </div>
                                                    <div className="h-1.5 w-full bg-black/50 rounded-full overflow-hidden">
                                                        <div
                                                            className="h-full bg-blue-500 rounded-full transition-all duration-300 ease-out"
                                                            style={{ width: `${(jobProgress.current / jobProgress.total) * 100}%` }}
                                                        />
                                                    </div>
                                                </div>
                                            )}
                                        </div>

                                        {jobStreamStatus === 'done' && completedEvalRunId && (
                                            <div className="mt-4 p-4 bg-green-50 border border-green-200 rounded-lg text-center">
                                                <p className="text-green-800 font-medium mb-3">Evaluation Complete!</p>
                                                <Link
                                                    href={`/runs/${completedEvalRunId}`}
                                                    onClick={() => setShowEvalModal(false)}
                                                    className="inline-flex items-center gap-2 px-5 py-2.5 bg-green-600 hover:bg-green-700 text-white text-sm font-bold rounded shadow transition-colors"
                                                >
                                                    View Eval Run {completedEvalRunId}
                                                </Link>
                                            </div>
                                        )}
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>
                )}

                {/* Compare Modal */}
                {showCompareModal && (
                    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/50 backdrop-blur-sm">
                        <div className="bg-gray-50 rounded-xl shadow-2xl w-full max-w-6xl max-h-[90vh] flex flex-col overflow-hidden border border-gray-200">
                            <div className="px-6 py-4 border-b border-gray-200 flex items-center justify-between bg-white z-10 shadow-sm">
                                <h2 className="text-xl font-bold text-gray-800 flex items-center gap-2">
                                    <SplitSquareHorizontal className="w-5 h-5 text-mq-red" />
                                    Compare Runs
                                </h2>
                                <button onClick={() => setShowCompareModal(false)} className="text-gray-400 hover:text-gray-600 transition-colors">
                                    <X className="w-6 h-6" />
                                </button>
                            </div>

                            <div className="p-6 overflow-y-auto flex-1 flex flex-col gap-6">
                                {/* Header Controls */}
                                <div className="grid grid-cols-2 gap-8 bg-white p-4 rounded-xl border border-gray-200 shadow-sm">
                                    <div>
                                        <h3 className="text-xs uppercase tracking-wider text-gray-400 font-bold mb-2">Base Run (A)</h3>
                                        <div className="text-lg font-mono font-bold text-mq-charcoal">{run_id}</div>
                                        <div className="text-sm text-gray-500 capitalize">{run.run.task || 'Unknown'} - {run.run.dataset}</div>
                                    </div>
                                    <div>
                                        <h3 className="text-xs uppercase tracking-wider text-gray-400 font-bold mb-2">Target Run (B)</h3>
                                        <select
                                            value={compareTargetId}
                                            onChange={e => setCompareTargetId(e.target.value)}
                                            className="w-full border-gray-300 rounded-md shadow-sm focus:ring-mq-red focus:border-mq-red sm:text-sm p-2 bg-white border font-mono"
                                        >
                                            <option value="">-- Select run to compare --</option>
                                            {allRuns.map((r) => (
                                                <option key={r.run_id} value={r.run_id}>
                                                    {r.run_id.substring(0, 8)}... ({r.task || 'N/A'}, {r.kind || 'N/A'})
                                                </option>
                                            ))}
                                        </select>
                                    </div>
                                </div>

                                {compareTargetId && compareLoading && (
                                    <div className="flex py-12 items-center justify-center text-gray-400">
                                        <RefreshCw className="w-8 h-8 animate-spin" />
                                    </div>
                                )}

                                {compareTargetId && !compareLoading && compareMetrics && (
                                    <div className="space-y-6">
                                        {/* Metrics Comparison */}
                                        <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-6">
                                            <h3 className="text-lg font-bold text-mq-charcoal mb-4">Quantitative Metrics</h3>
                                            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                                                {Object.keys(metrics?.final || {}).map(metricKey => {
                                                    const valA = metrics?.final?.[metricKey];
                                                    const valB = compareMetrics.final?.[metricKey];
                                                    if (valA === undefined || valA === null) return null;

                                                    const numA = Number(valA);
                                                    const numB = Number(valB || 0);
                                                    const delta = numB - numA;
                                                    const deltaColor = delta > 0 ? "text-green-600" : delta < 0 ? "text-red-500" : "text-gray-400";
                                                    const deltaSign = delta > 0 ? "+" : "";

                                                    return (
                                                        <div key={metricKey} className="bg-gray-50 p-4 rounded-lg border border-gray-100 flex flex-col items-center text-center">
                                                            <div className="text-xs font-bold text-gray-500 uppercase tracking-widest mb-3 w-full border-b border-gray-200 pb-2">{metricKey.replace(/_/g, ' ')}</div>
                                                            <div className="flex w-full justify-between px-2 mb-2">
                                                                <div className="flex flex-col items-center">
                                                                    <span className="text-[10px] text-gray-400 uppercase font-bold">Run A</span>
                                                                    <span className="font-mono font-medium">{numA.toFixed(3)}</span>
                                                                </div>
                                                                <div className="flex flex-col items-center">
                                                                    <span className="text-[10px] text-gray-400 uppercase font-bold">Run B</span>
                                                                    <span className="font-mono font-bold text-mq-charcoal">{numB.toFixed(3)}</span>
                                                                </div>
                                                            </div>
                                                            <div className={`text-xs font-mono font-bold px-2 py-0.5 rounded-full ${delta > 0 ? 'bg-green-100' : delta < 0 ? 'bg-red-50' : 'bg-gray-100'} ${deltaColor}`}>
                                                                {delta === 0 ? "No change" : `${deltaSign}${(delta).toFixed(3)}`}
                                                            </div>
                                                        </div>
                                                    )
                                                })}
                                            </div>
                                            {(!metrics?.final || Object.keys(metrics.final).length === 0) && (
                                                <div className="text-center text-gray-400 py-4 border-2 border-dashed border-gray-100 rounded">Base Run has no metrics mapped.</div>
                                            )}
                                        </div>

                                        {/* Qualitative Comparison */}
                                        <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-6">
                                            <h3 className="text-lg font-bold text-mq-charcoal mb-4">Qualitative Outputs (First 20)</h3>
                                            <div className="space-y-4">
                                                {samples?.items && samples.items.length > 0 ? samples.items.slice(0, 20).map((sampleA, idx) => {
                                                    const sampleB = compareSamples?.items?.find(s => s.stimulus_id === sampleA.stimulus_id) || compareSamples?.items?.[idx];

                                                    return (
                                                        <div key={idx} className="bg-gray-50 border border-gray-200 rounded-lg p-4 font-serif">
                                                            <div className="flex justify-between border-b border-gray-200 pb-2 mb-3">
                                                                <span className="text-xs font-mono font-bold text-gray-400 bg-white px-2 py-1 rounded shadow-sm border border-gray-100">STIM: {sampleA.stimulus_id || idx}</span>
                                                                {sampleA.reference && (
                                                                    <span className="text-sm text-gray-600"><span className="font-sans font-bold text-xs uppercase tracking-wide mr-1 text-gray-800">Ground Truth:</span> {sampleA.reference}</span>
                                                                )}
                                                            </div>
                                                            <div className="grid grid-cols-2 gap-6">
                                                                <div className="border-r border-gray-200 pr-6">
                                                                    <div className="text-[10px] font-sans font-bold text-gray-400 uppercase mb-2">Run A Output</div>
                                                                    <div className="text-base text-gray-800 leading-relaxed">&quot;{sampleA.prediction}&quot;</div>
                                                                </div>
                                                                <div>
                                                                    <div className="text-[10px] font-sans font-bold text-mq-red uppercase mb-2">Run B Output</div>
                                                                    <div className="text-base font-medium text-mq-charcoal leading-relaxed">{sampleB ? `"${sampleB.prediction}"` : <span className="text-red-300 italic">Not found in Run B</span>}</div>
                                                                </div>
                                                            </div>
                                                        </div>
                                                    )
                                                }) : (
                                                    <div className="text-center text-gray-400 py-8 border-2 border-dashed border-gray-100 rounded">No samples exported for Base Run.</div>
                                                )}
                                            </div>
                                        </div>
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>
                )}
            </main>
        </div>
    );
}

function Card({ title, value, className = "" }: { title: string, value: React.ReactNode, className?: string }) {
    return (
        <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-4 flex flex-col justify-center">
            <div className="text-xs uppercase tracking-wider font-semibold text-gray-400 mb-1">{title}</div>
            <div className={`text-lg font-bold text-mq-charcoal truncate ${className}`}>{value}</div>
        </div>
    );
}
