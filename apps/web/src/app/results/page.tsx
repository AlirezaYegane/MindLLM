"use client";

import { useEffect, useState, useMemo } from "react";
import MQHeader from "@/components/MQHeader";
import { getRuns, getMetrics, RunSummary, MetricsResponse } from "@/lib/api";
import Link from "next/link";
import { Trophy, Filter, RefreshCw, BarChart2 } from "lucide-react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RechartsTooltip, ResponsiveContainer } from "recharts";

type EvalRunData = RunSummary & {
    metrics: Record<string, number | null> | null;
    primary_metric_name: string;
    primary_metric_value: number | null;
};

export default function ResultsPage() {
    const [evalRuns, setEvalRuns] = useState<EvalRunData[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

    // Filters
    const [filterTask, setFilterTask] = useState<string>("all");
    const [filterSubject, setFilterSubject] = useState<string>("all");
    const [filterMode, setFilterMode] = useState<string>("all");
    const [searchQuery, setSearchQuery] = useState("");

    useEffect(() => {
        async function fetchData() {
            try {
                setLoading(true);
                const runsRes = await getRuns();
                const evals = runsRes.runs.filter(r => r.kind === "eval");

                // Fetch metrics parallel
                const metricsPromises = evals.map(r => getMetrics(r.run_id).catch(() => null));
                const metricsResults = await Promise.all(metricsPromises);

                const enriched: EvalRunData[] = evals.map((run, i) => {
                    const finalMetrics = metricsResults[i]?.final || null;
                    let pName = "—";
                    let pVal: number | null = null;

                    if (finalMetrics) {
                        if (finalMetrics["cider"] !== undefined && finalMetrics["cider"] !== null) {
                            pName = "CIDEr";
                            pVal = finalMetrics["cider"];
                        } else if (finalMetrics["cider_mock"] !== undefined && finalMetrics["cider_mock"] !== null) {
                            pName = "CIDEr";
                            pVal = finalMetrics["cider_mock"];
                        } else if (finalMetrics["accuracy"] !== undefined && finalMetrics["accuracy"] !== null) {
                            pName = "Accuracy";
                            pVal = finalMetrics["accuracy"];
                        } else if (finalMetrics["exact_match_acc"] !== undefined && finalMetrics["exact_match_acc"] !== null) {
                            pName = "Exact Match";
                            pVal = finalMetrics["exact_match_acc"];
                        }
                    }

                    return {
                        ...run,
                        metrics: finalMetrics,
                        primary_metric_name: pName,
                        primary_metric_value: pVal
                    };
                });

                // Sort descending by created_at natively first
                enriched.sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime());
                setEvalRuns(enriched);
            } catch (err) {
                if (err instanceof Error) {
                    setError(err.message || "Failed to load results");
                } else {
                    setError("Failed to load results");
                }
            } finally {
                setLoading(false);
            }
        }
        fetchData();
    }, []);

    // Derived states
    const tasks = useMemo(() => Array.from(new Set(evalRuns.map(r => r.task).filter(Boolean))), [evalRuns]);
    const subjects = useMemo(() => Array.from(new Set(evalRuns.map(r => r.subject).filter(Boolean))), [evalRuns]);
    const modes = useMemo(() => Array.from(new Set(evalRuns.map(r => r.mode).filter(Boolean))), [evalRuns]);

    const filteredRuns = useMemo(() => {
        return evalRuns.filter(r => {
            if (filterTask !== "all" && r.task !== filterTask) return false;
            if (filterSubject !== "all" && r.subject !== filterSubject) return false;
            if (filterMode !== "all" && r.mode !== filterMode) return false;
            if (searchQuery && !r.run_id.toLowerCase().includes(searchQuery.toLowerCase())) return false;
            return true;
        });
    }, [evalRuns, filterTask, filterSubject, filterMode, searchQuery]);

    const stats = useMemo(() => {
        let bestCap = 0;
        let bestQA = 0;
        evalRuns.forEach(r => {
            if (r.task === "captioning" && r.primary_metric_value) {
                bestCap = Math.max(bestCap, r.primary_metric_value);
            } else if (r.task === "qa" && r.primary_metric_value) {
                bestQA = Math.max(bestQA, r.primary_metric_value);
            }
        });
        return { bestCap, bestQA, total: evalRuns.length };
    }, [evalRuns]);

    const chartData = useMemo(() => {
        // Sort ascending by time for the chart
        const sorted = [...filteredRuns].sort((a, b) => new Date(a.created_at).getTime() - new Date(b.created_at).getTime());
        return sorted.map(r => ({
            name: r.run_id.substring(0, 8),
            metric: r.primary_metric_value || 0,
            date: new Date(r.created_at).toLocaleDateString()
        }));
    }, [filteredRuns]);

    return (
        <div className="min-h-screen bg-gray-50 font-sans flex flex-col">
            <MQHeader />

            <main className="flex-1 max-w-7xl w-full mx-auto p-6 md:p-8 space-y-6">
                {/* Header */}
                <div className="flex items-center justify-between">
                    <div>
                        <h1 className="text-3xl font-bold text-mq-charcoal tracking-tight flex items-center gap-3">
                            <Trophy className="w-8 h-8 text-mq-red" />
                            Results Leaderboard
                        </h1>
                        <p className="text-gray-500 mt-1">Compare evaluation metrics across MindLLM runs.</p>
                    </div>
                </div>

                {loading ? (
                    <div className="flex flex-col items-center justify-center py-20 text-gray-500">
                        <RefreshCw className="w-8 h-8 animate-spin text-mq-red mb-4" />
                        <p>Loading Evaluation Results...</p>
                    </div>
                ) : error ? (
                    <div className="bg-red-50 text-red-600 p-4 rounded-lg border border-red-100 text-center">
                        {error}
                    </div>
                ) : (
                    <>
                        {/* Summary Cards */}
                        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                            <Card title="Best Captioning (CIDEr)" value={stats.bestCap > 0 ? stats.bestCap.toFixed(3) : "—"} />
                            <Card title="Best QA (Accuracy)" value={stats.bestQA > 0 ? `${(stats.bestQA * 100).toFixed(1)}%` : "—"} />
                            <Card title="Total Eval Jobs" value={stats.total} />
                        </div>

                        {/* Chart and Filters Row */}
                        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

                            {/* Trend Chart */}
                            <div className="lg:col-span-2 bg-white rounded-xl shadow-sm border border-gray-200 p-6 h-[300px] flex flex-col">
                                <h3 className="text-lg font-bold text-mq-charcoal mb-4 flex items-center gap-2">
                                    <BarChart2 className="w-5 h-5 text-gray-400" />
                                    Metric Trend (Filtered)
                                </h3>
                                <div className="flex-1 min-h-0">
                                    {chartData.length > 0 ? (
                                        <ResponsiveContainer width="100%" height="100%">
                                            <LineChart data={chartData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                                                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E7EB" />
                                                <XAxis dataKey="name" stroke="#9CA3AF" fontSize={11} />
                                                <YAxis stroke="#4B5563" fontSize={11} domain={['auto', 'auto']} />
                                                <RechartsTooltip
                                                    contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)', fontSize: '12px' }}
                                                />
                                                <Line type="monotone" dataKey="metric" stroke="#A6192E" strokeWidth={3} dot={{ r: 4, fill: "#A6192E" }} activeDot={{ r: 6 }} />
                                            </LineChart>
                                        </ResponsiveContainer>
                                    ) : (
                                        <div className="h-full flex items-center justify-center text-gray-400">No data points.</div>
                                    )}
                                </div>
                            </div>

                            {/* Filters */}
                            <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-6 flex flex-col space-y-4">
                                <h3 className="text-lg font-bold text-mq-charcoal flex items-center gap-2 border-b border-gray-100 pb-3">
                                    <Filter className="w-5 h-5 text-gray-400" />
                                    Filters
                                </h3>
                                <div>
                                    <label className="block text-xs uppercase tracking-wider text-gray-500 font-semibold mb-1">Search Run ID</label>
                                    <input
                                        type="text"
                                        value={searchQuery}
                                        onChange={e => setSearchQuery(e.target.value)}
                                        className="w-full border-gray-300 rounded-md shadow-sm text-sm p-2 border focus:ring-mq-red focus:border-mq-red"
                                        placeholder="Type to filter..."
                                    />
                                </div>
                                <div className="grid grid-cols-2 lg:grid-cols-1 gap-4">
                                    <div>
                                        <label className="block text-xs uppercase tracking-wider text-gray-500 font-semibold mb-1">Task</label>
                                        <select value={filterTask} onChange={e => setFilterTask(e.target.value)} className="w-full border-gray-300 rounded-md shadow-sm text-sm p-2 bg-white border">
                                            <option value="all">All Tasks</option>
                                            {tasks.map(t => <option key={t} value={t || ""}>{t}</option>)}
                                        </select>
                                    </div>
                                    <div>
                                        <label className="block text-xs uppercase tracking-wider text-gray-500 font-semibold mb-1">Subject</label>
                                        <select value={filterSubject} onChange={e => setFilterSubject(e.target.value)} className="w-full border-gray-300 rounded-md shadow-sm text-sm p-2 bg-white border">
                                            <option value="all">All Subjects</option>
                                            {subjects.map(s => <option key={s} value={s || ""}>{s}</option>)}
                                        </select>
                                    </div>
                                    <div className="col-span-2 lg:col-span-1">
                                        <label className="block text-xs uppercase tracking-wider text-gray-500 font-semibold mb-1">Mode</label>
                                        <select value={filterMode} onChange={e => setFilterMode(e.target.value)} className="w-full border-gray-300 rounded-md shadow-sm text-sm p-2 bg-white border">
                                            <option value="all">All Modes</option>
                                            {modes.map(m => <option key={m} value={m || ""}>{m?.replace('fmri_', '')}</option>)}
                                        </select>
                                    </div>
                                </div>
                            </div>

                        </div>

                        {/* Leaderboard Table */}
                        <div className="bg-white rounded-xl shadow-sm border border-gray-200 overflow-hidden">
                            <div className="overflow-x-auto">
                                <table className="w-full text-left text-sm text-gray-600">
                                    <thead className="text-xs text-mq-charcoal uppercase bg-gray-50 border-b border-gray-200">
                                        <tr>
                                            <th className="px-6 py-4 font-semibold">Run ID</th>
                                            <th className="px-6 py-4 font-semibold">Task</th>
                                            <th className="px-6 py-4 font-semibold">Dataset</th>
                                            <th className="px-6 py-4 font-semibold">Subject</th>
                                            <th className="px-6 py-4 font-semibold">Mode</th>
                                            <th className="px-6 py-4 font-semibold border-x border-gray-200 bg-gray-100/50 text-center">Primary Metric</th>
                                            <th className="px-6 py-4 font-semibold">Created</th>
                                        </tr>
                                    </thead>
                                    <tbody className="divide-y divide-gray-100">
                                        {filteredRuns.length > 0 ? filteredRuns.map((run) => (
                                            <tr key={run.run_id} className="hover:bg-gray-50/50 transition-colors">
                                                <td className="px-6 py-4 font-mono font-medium text-mq-red">
                                                    <Link href={`/runs/${run.run_id}`} className="hover:underline">
                                                        {run.run_id.substring(0, 16)}...
                                                    </Link>
                                                </td>
                                                <td className="px-6 py-4 capitalize">{run.task || "—"}</td>
                                                <td className="px-6 py-4">{run.dataset || "—"}</td>
                                                <td className="px-6 py-4">{run.subject || "—"}</td>
                                                <td className="px-6 py-4 capitalize">{run.mode?.replace('fmri_', '') || "—"}</td>
                                                <td className="px-6 py-4 border-x border-gray-100 text-center font-bold text-gray-900 bg-gray-50/20">
                                                    {run.primary_metric_value !== null ? (
                                                        <div className="flex flex-col">
                                                            <span>{run.primary_metric_value.toFixed(4)}</span>
                                                            <span className="text-[10px] text-gray-400 font-normal uppercase">{run.primary_metric_name}</span>
                                                        </div>
                                                    ) : "—"}
                                                </td>
                                                <td className="px-6 py-4 font-mono text-xs text-gray-400">
                                                    {new Date(run.created_at).toLocaleString()}
                                                </td>
                                            </tr>
                                        )) : (
                                            <tr>
                                                <td colSpan={7} className="px-6 py-12 text-center text-gray-400">
                                                    No evaluation runs found matching filters.
                                                </td>
                                            </tr>
                                        )}
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </>
                )}
            </main>
        </div>
    );
}

function Card({ title, value }: { title: string, value: React.ReactNode }) {
    return (
        <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-6 flex flex-col justify-center">
            <div className="text-sm uppercase tracking-wider font-semibold text-gray-500 mb-2">{title}</div>
            <div className="text-3xl font-bold text-mq-charcoal truncate">{value}</div>
        </div>
    );
}
