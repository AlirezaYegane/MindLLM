import { Activity, Cpu, Database, Network } from "lucide-react";

interface StatusChipsProps {
    status: "Idle" | "Running";
}

export function StatusChips({ status }: StatusChipsProps) {
    return (
        <div className="flex flex-wrap items-center gap-3">
            {/* Backend Chip */}
            <div className="flex items-center gap-1.5 px-3 py-1.5 bg-gray-100 text-mq-charcoal rounded-full text-xs font-semibold border border-gray-200 shadow-sm">
                <Database className="w-3.5 h-3.5" />
                <span>Mock Backend</span>
            </div>

            {/* Connection Chip */}
            <div className="flex items-center gap-1.5 px-3 py-1.5 bg-mq-success/10 text-mq-success rounded-full text-xs font-semibold border border-mq-success/20 shadow-sm">
                <Network className="w-3.5 h-3.5" />
                <span>Connected</span>
            </div>

            {/* Checkpoint Chip */}
            <div className="flex items-center gap-1.5 px-3 py-1.5 bg-gray-100 text-mq-charcoal rounded-full text-xs font-semibold border border-gray-200 shadow-sm">
                <span className="opacity-70">Checkpoint:</span>
                <span>gpt2-mindllm-v1</span>
            </div>

            {/* Device Chip */}
            <div className="flex items-center gap-1.5 px-3 py-1.5 bg-gray-100 text-mq-charcoal rounded-full text-xs font-semibold border border-gray-200 shadow-sm">
                <Cpu className="w-3.5 h-3.5" />
                <span>GPU (Mock)</span>
            </div>

            {/* Status Line */}
            <div className="flex items-center gap-2 ml-auto">
                <div className={`flex items-center justify-center w-5 h-5 rounded-full ${status === 'Running' ? 'bg-mq-red/20' : 'bg-gray-200'}`}>
                    <div className={`w-2 h-2 rounded-full ${status === 'Running' ? 'bg-mq-red animate-pulse' : 'bg-gray-400'}`} />
                </div>
                <span className={`text-sm font-semibold tracking-wide uppercase ${status === 'Running' ? 'text-mq-red' : 'text-gray-500'}`}>
                    {status}
                </span>
            </div>
        </div>
    );
}
