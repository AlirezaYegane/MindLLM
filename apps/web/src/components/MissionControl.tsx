"use client";

import { useState, useEffect } from "react";
import { StatusChips } from "./StatusChips";
import { Quickstart } from "./Quickstart";
import { LiveOutput } from "./LiveOutput";
import { LiveLogs } from "./LiveLogs";
import { HealthCharts } from "./HealthCharts";

// --- Types ---
type SessionStatus = "Idle" | "Running";

interface HealthDataPoint {
    time: string;
    latency: number;
    buffer: number;
    confidence: number;
}

interface LogEntry {
    id: string;
    timestamp: string;
    message: string;
    level: "info" | "success" | "alert" | "debug";
}

// --- Mock Data Generators ---
const mockSentences = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello world, streaming brain signals.",
    "Decoded text from fMRI task.",
    "Subject appears to be resting.",
    "Live generative output stream active.",
];

const mockLogs: LogEntry[] = [
    { id: "1", timestamp: new Date().toLocaleTimeString(), message: "System initialized. Backend ready.", level: "info" },
    { id: "2", timestamp: new Date().toLocaleTimeString(), message: "Connected to GPU (Mock).", level: "success" },
];

export function MissionControl() {
    const [status, setStatus] = useState<SessionStatus>("Idle");

    // Streaming State
    const [healthData, setHealthData] = useState<HealthDataPoint[]>([{ time: "0s", latency: 50, buffer: 0, confidence: 0 }]);
    const [logs, setLogs] = useState<LogEntry[]>(mockLogs);
    const [outputBuffer, setOutputBuffer] = useState<string>("");
    const [history, setHistory] = useState<string[]>([]);

    // Simulation loop
    useEffect(() => {
        if (status !== "Running") return;

        let timeTick = 0;

        const interval = setInterval(() => {
            timeTick += 0.5;

            // Update charts
            setHealthData(prev => {
                const newData = [...prev];
                if (newData.length > 20) newData.shift(); // Keep last 20 points

                newData.push({
                    time: `${timeTick}s`,
                    latency: Math.max(10, Math.min(200, (prev[prev.length - 1]?.latency || 50) + (Math.random() * 40 - 20))),
                    buffer: Math.max(0, Math.min(100, (prev[prev.length - 1]?.buffer || 0) + (Math.random() * 10 - 2))),
                    confidence: Math.random() * 0.4 + 0.5 // 0.5 - 0.9 range
                });

                return newData;
            });

            // Update text occasionally (every ~3 seconds)
            if (Math.random() > 0.8) {
                const newWord = mockSentences[Math.floor(Math.random() * mockSentences.length)].split(" ")[0];
                setOutputBuffer(prev => {
                    const split = prev.split(" ");
                    if (split.length > 15) {
                        // move to history
                        setHistory(h => [prev, ...h].slice(0, 10)); // Keep 10 history items
                        return newWord + " ";
                    }
                    return prev + newWord + " ";
                });
            }

            // Update logs occasionally
            if (Math.random() > 0.85) {
                setLogs(prev => {
                    const levels: ("info" | "success" | "alert")[] = ["info", "info", "info", "success", "alert"];
                    const level = levels[Math.floor(Math.random() * levels.length)];
                    const msgs = {
                        info: "Processing chunk seq_" + Math.floor(Math.random() * 1000),
                        success: "Buffer flushed to database successfully.",
                        alert: "Latency spike detected temporarily."
                    };
                    return [...prev, {
                        id: Math.random().toString(),
                        timestamp: new Date().toLocaleTimeString(),
                        message: msgs[level],
                        level
                    }];
                });
            }

        }, 500); // 500ms tick

        return () => clearInterval(interval);
    }, [status]);

    const handleStart = () => {
        setStatus("Running");
        setLogs(prev => [...prev, {
            id: "start", timestamp: new Date().toLocaleTimeString(), message: "Session Started. Beginning stream.", level: "success"
        }]);
    };

    const handleStop = () => {
        setStatus("Idle");
        setLogs(prev => [...prev, {
            id: "stop", timestamp: new Date().toLocaleTimeString(), message: "Session Stopped by user.", level: "info"
        }]);
    };

    return (
        <div className="flex flex-col gap-10">
            <StatusChips status={status} />

            <Quickstart status={status} onStart={handleStart} onStop={handleStop} />

            {/* Main 3-Column Grid */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-8 h-[600px]">
                {/* LEFT: Session Setup (Placeholder as per requirements, Quickstart handles most of this now, but kept for layout if needed, though requirements say "Basic settings shown") */}
                <div className="bg-white rounded-[16px] shadow-subtle p-6 border border-mq-sand-2 flex flex-col h-full">
                    <h2 className="text-xl font-semibold mb-4 text-mq-charcoal border-b border-mq-sand-2 pb-3">
                        Session Settings
                    </h2>
                    <div className="flex-1 flex flex-col gap-4 text-sm text-mq-info">
                        <p>Quickstart handles primary configuration.</p>
                        <p>In a full implementation, this panel contains detailed dataset mappings, API keys, and model architectural overrides.</p>
                    </div>
                </div>

                {/* CENTER: Live Output */}
                <div className="flex flex-col h-full">
                    <h2 className="text-xl font-semibold mb-4 text-mq-charcoal border-b border-mq-sand-2 pb-3">
                        Live Output
                    </h2>
                    <div className="flex-1 min-h-0">
                        <LiveOutput outputBuffer={outputBuffer} history={history} />
                    </div>
                </div>

                {/* RIGHT: Health & Logs */}
                <div className="flex flex-col h-full gap-4">
                    <h2 className="text-xl font-semibold mb-4 text-mq-charcoal border-b border-mq-sand-2 pb-3">
                        Health &amp; Logs
                    </h2>
                    <div className="flex-[3] min-h-0">
                        <HealthCharts data={healthData} />
                    </div>
                    <div className="flex-[2] min-h-0 pt-4">
                        <LiveLogs logs={logs} />
                    </div>
                </div>
            </div>
        </div>
    );
}
