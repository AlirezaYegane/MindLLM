import { useState } from "react";
import { Play, Square, Settings2, ChevronDown, ChevronUp } from "lucide-react";

interface QuickstartProps {
    status: "Idle" | "Running";
    onStart: () => void;
    onStop: () => void;
}

export function Quickstart({ status, onStart, onStop }: QuickstartProps) {
    const [advancedOpen, setAdvancedOpen] = useState(false);

    return (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">

            {/* Card 1: Select Subject */}
            <div className="bg-white rounded-[16px] shadow-subtle p-6 border border-mq-sand-2 flex flex-col gap-4">
                <h2 className="text-lg font-semibold text-mq-charcoal tracking-tight">1. Select Subject</h2>
                <div className="flex flex-col gap-3 flex-1">
                    <label className="text-sm font-medium text-mq-info">Subject ID</label>
                    <select className="w-full border border-gray-300 rounded-lg p-2.5 text-sm bg-gray-50 text-mq-charcoal focus:ring-mq-red focus:border-mq-red outline-none">
                        <option>Subject 01 (Resting State)</option>
                        <option>Subject 02 (Task Reading)</option>
                        <option>Subject 03 (Task Speaking)</option>
                    </select>
                    <label className="text-sm font-medium text-mq-info mt-2">Input Modality</label>
                    <div className="flex items-center gap-4">
                        <label className="flex items-center gap-2 text-sm cursor-pointer">
                            <input type="radio" name="modality" defaultChecked className="text-mq-red focus:ring-mq-red" />
                            EEG (128-ch)
                        </label>
                        <label className="flex items-center gap-2 text-sm cursor-pointer">
                            <input type="radio" name="modality" className="text-mq-red focus:ring-mq-red" />
                            fMRI (BOLD)
                        </label>
                    </div>
                </div>
            </div>

            {/* Card 2: Choose Model */}
            <div className="bg-white rounded-[16px] shadow-subtle p-6 border border-mq-sand-2 flex flex-col gap-4">
                <h2 className="text-lg font-semibold text-mq-charcoal tracking-tight">2. Loading Parameters</h2>
                <div className="flex flex-col gap-3 flex-1">
                    <label className="text-sm font-medium text-mq-info">Active Checkpoint</label>
                    <select className="w-full border border-gray-300 rounded-lg p-2.5 text-sm bg-gray-50 text-mq-charcoal focus:ring-mq-red focus:border-mq-red outline-none">
                        <option>gpt2-mindllm-v1-epoch4</option>
                        <option>gpt2-mindllm-v0-baseline</option>
                        <option>llama3-8b-brain-instruct</option>
                    </select>

                    <button
                        type="button"
                        onClick={() => setAdvancedOpen(!advancedOpen)}
                        className="flex items-center gap-2 text-sm text-mq-info hover:text-mq-charcoal mt-2 pt-2 border-t border-gray-100 transition-colors"
                    >
                        <Settings2 className="w-4 h-4" />
                        Advanced Settings
                        {advancedOpen ? <ChevronUp className="w-4 h-4 ml-auto" /> : <ChevronDown className="w-4 h-4 ml-auto" />}
                    </button>

                    {advancedOpen && (
                        <div className="flex flex-col gap-3 mt-1 animate-in fade-in slide-in-from-top-2">
                            <div className="flex items-center justify-between">
                                <span className="text-xs text-mq-info">Temperature</span>
                                <span className="text-xs font-mono text-mq-charcoal">0.7</span>
                            </div>
                            <input type="range" min="0" max="2" step="0.1" defaultValue="0.7" className="w-full accent-mq-red" />
                            <div className="flex items-center justify-between mt-1">
                                <span className="text-xs text-mq-info">Top-P</span>
                                <span className="text-xs font-mono text-mq-charcoal">0.9</span>
                            </div>
                            <input type="range" min="0" max="1" step="0.05" defaultValue="0.9" className="w-full accent-mq-red" />
                        </div>
                    )}
                </div>
            </div>

            {/* Card 3: Controls */}
            <div className="bg-white rounded-[16px] shadow-subtle p-6 border border-mq-sand-2 flex flex-col gap-4 justify-between">
                <h2 className="text-lg font-semibold text-mq-charcoal tracking-tight">3. Controls</h2>
                <p className="text-sm text-mq-info">
                    Ready to begin real-time mental decoding. Ensure subject is properly connected before streaming.
                </p>

                <div className="flex flex-col gap-3 mt-auto">
                    {status === "Idle" ? (
                        <button
                            onClick={onStart}
                            className="w-full flex items-center justify-center gap-2 bg-mq-red text-white font-semibold py-3 px-4 rounded-lg shadow hover:bg-mq-red/90 transition-all active:scale-[0.98]"
                        >
                            <Play className="w-5 h-5 fill-current" />
                            Start Session
                        </button>
                    ) : (
                        <button
                            onClick={onStop}
                            className="w-full flex items-center justify-center gap-2 bg-mq-alert text-white font-semibold py-3 px-4 rounded-lg shadow hover:bg-mq-alert/90 transition-all active:scale-[0.98]"
                        >
                            <Square className="w-5 h-5 fill-current" />
                            Stop Session
                        </button>
                    )}
                </div>
            </div>

        </div>
    );
}
