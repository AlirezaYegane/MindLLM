import { useState, useRef, useEffect } from "react";
import { Terminal, ToggleLeft, ToggleRight } from "lucide-react";

interface LogEntry {
    id: string;
    timestampLabel: string;
    message: string;
    level: "info" | "success" | "alert" | "debug";
}

interface LiveLogsProps {
    logs: LogEntry[];
}

export function LiveLogs({ logs }: LiveLogsProps) {
    const [autoScroll, setAutoScroll] = useState(true);
    const containerRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (autoScroll && containerRef.current) {
            containerRef.current.scrollTop = containerRef.current.scrollHeight;
        }
    }, [logs, autoScroll]);

    return (
        <div className="bg-[#1e1e1e] rounded-[16px] shadow-subtle border border-gray-800 flex flex-col h-full overflow-hidden text-gray-300 font-mono text-xs">
            {/* Header */}
            <div className="px-4 py-3 border-b border-gray-700 flex items-center justify-between bg-[#2d2d2d]">
                <div className="flex items-center gap-2">
                    <Terminal className="w-4 h-4 text-gray-400" />
                    <h3 className="font-semibold text-gray-200 tracking-wide uppercase text-xs">Live Event Logs</h3>
                </div>
                <button
                    onClick={() => setAutoScroll(!autoScroll)}
                    className="flex items-center gap-1.5 text-gray-400 hover:text-white transition-colors"
                >
                    {autoScroll ? <ToggleRight className="w-5 h-5 text-mq-success" /> : <ToggleLeft className="w-5 h-5" />}
                    <span className="text-[10px] uppercase font-bold tracking-wider">{autoScroll ? 'AUTO-SCROLL ON' : 'AUTO-SCROLL OFF'}</span>
                </button>
            </div>

            {/* Logs container */}
            <div className="flex-1 overflow-y-auto p-4 flex flex-col gap-1.5 scroll-smooth" ref={containerRef}>
                {logs.map((log) => {
                    let colorClass = "text-gray-400";
                    if (log.level === "alert") colorClass = "text-[#ff6b6b]";
                    else if (log.level === "success") colorClass = "text-[#51cf66]";
                    else if (log.level === "info") colorClass = "text-[#339af0]";

                    return (
                        <div key={log.id} className="flex gap-3 hover:bg-white/5 px-2 py-0.5 rounded ml-[-8px]">
                            <span className="text-gray-500 shrink-0">{log.timestampLabel}</span>
                            <span className={`${colorClass} font-bold shrink-0 w-16 uppercase`}>[{log.level}]</span>
                            <span className="text-gray-300 break-words">{log.message}</span>
                        </div>
                    );
                })}
                {logs.length === 0 && (
                    <div className="text-gray-500 italic flex items-center justify-center h-full">System initializing... waiting for events.</div>
                )}
            </div>
        </div>
    );
}
