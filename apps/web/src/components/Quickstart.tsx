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
                    <label className="text-sm font-medium text-mq-info">Subject &amp; ROI</label>
                    <div className="flex gap-2">
                        <select className="w-1/2 border border-gray-300 rounded-lg p-2.5 text-sm bg-gray-50 text-mq-charcoal focus:ring-mq-red focus:border-mq-red outline-none text-ellipsis">
                            <option>Subject 01</option>
                            <option>Subject 02</option>
                            <option>Subject 03</option>
                        </select>
                        <select className="w-1/2 border border-gray-300 rounded-lg p-2.5 text-sm bg-gray-50 text-mq-charcoal focus:ring-mq-red focus:border-mq-red outline-none text-ellipsis">
                            <option title="Whole Brain">Whole Brain</option>
                            <option title="V1/V2">V1/V2</option>
                            <option title="DMN">DMN</option>
                        </select>
                    </div>

                    <label className="text-sm font-medium text-mq-info mt-2">fMRI Input Mode</label>
                    <div className="flex items-center gap-4">
                        <label className="flex items-center gap-2 text-sm cursor-pointer border border-gray-200 rounded-lg px-3 py-2 bg-gray-50 hover:bg-white flex-1 transition-colors">
                            <input type="radio" name="modality" defaultChecked className="text-mq-red focus:ring-mq-red accent-mq-red" />
                            Static Betas
                        </label>
                        <label className="flex items-center gap-2 text-sm cursor-pointer border border-gray-200 rounded-lg px-3 py-2 bg-gray-50 hover:bg-white flex-1 transition-colors">
                            <input type="radio" name="modality" className="text-mq-red focus:ring-mq-red accent-mq-red" />
                            Timeseries
                        </label>
                    </div>

                    <div className="grid grid-cols-2 gap-3 mt-1">
                        <div className="flex flex-col">
                            <label className="text-xs font-medium text-mq-info mb-1">TR (seconds)</label>
                            <input type="number" defaultValue={2.0} step={0.1} className="w-full border border-gray-300 rounded-lg p-2 text-sm bg-gray-50 text-mq-charcoal outline-none focus:border-mq-red" />
                        </div>
                        <div className="flex flex-col">
                            <label className="text-xs font-medium text-mq-info mb-1">Window (TRs)</label>
                            <input type="number" defaultValue={12} className="w-full border border-gray-300 rounded-lg p-2 text-sm bg-gray-50 text-mq-charcoal outline-none focus:border-mq-red" />
                        </div>
                    </div>
                </div>
            </div>

            {/* Card 2: Choose Model */}
            <div className="bg-white rounded-[16px] shadow-subtle p-6 border border-mq-sand-2 flex flex-col gap-4">
                <h2 className="text-lg font-semibold text-mq-charcoal tracking-tight">2. Task &amp; Context</h2>
                <div className="flex flex-col gap-3 flex-1">
                    <label className="text-sm font-medium text-mq-info">Cognitive Task</label>
                    <select className="w-full border border-gray-300 rounded-lg p-2.5 text-sm bg-gray-50 text-mq-charcoal focus:ring-mq-red focus:border-mq-red outline-none">
                        <option>Brain Captioning (COCO)</option>
                        <option>VQA (BIT)</option>
                        <option>Instruction (BIT)</option>
                    </select>

                    <label className="text-sm font-medium text-mq-info mt-1">Instruction / Question</label>
                    <input type="text" placeholder="e.g. Describe what the subject is seeing." className="w-full border border-gray-300 rounded-lg p-2.5 text-sm bg-gray-50 text-mq-charcoal outline-none focus:border-mq-red" />

                    {/* Stimulus Row */}
                    <div className="flex items-center gap-3 bg-gray-50 border border-gray-200 rounded-lg p-2 mt-1">
                        <div className="w-10 h-10 bg-gray-200 border border-gray-300 rounded flex items-center justify-center shrink-0">
                            <span className="text-[10px] text-gray-400 font-bold">IMG</span>
                        </div>
                        <div className="flex flex-col">
                            <span className="text-xs font-semibold text-mq-charcoal">Stimulus Active</span>
                            <span className="text-[10px] font-mono text-mq-info">ID: coco_val_003492</span>
                        </div>
                    </div>

                    <button
                        type="button"
                        onClick={() => setAdvancedOpen(!advancedOpen)}
                        className="flex items-center gap-2 text-sm text-mq-info hover:text-mq-charcoal mt-2 pt-2 border-t border-gray-100 transition-colors"
                    >
                        <Settings2 className="w-4 h-4" />
                        Model &amp; Pipeline Settings
                        {advancedOpen ? <ChevronUp className="w-4 h-4 ml-auto" /> : <ChevronDown className="w-4 h-4 ml-auto" />}
                    </button>

                    {advancedOpen && (
                        <div className="flex flex-col gap-3 mt-1 animate-in fade-in slide-in-from-top-2">
                            <label className="text-xs font-medium text-mq-info">Active Checkpoint</label>
                            <select className="w-full border border-gray-300 rounded-lg p-2 text-sm bg-gray-50 text-mq-charcoal focus:ring-mq-red focus:border-mq-red outline-none">
                                <option>gpt2-mindllm-v1-epoch4</option>
                                <option>gpt2-mindllm-v0-baseline</option>
                                <option>llama3-8b-brain-instruct</option>
                            </select>
                        </div>
                    )}
                </div>
            </div>

            {/* Card 3: Controls */}
            <div className="bg-white rounded-[16px] shadow-subtle p-6 border border-mq-sand-2 flex flex-col gap-4 justify-between">
                <h2 className="text-lg font-semibold text-mq-charcoal tracking-tight">3. Controls</h2>
                <div className="flex flex-col gap-2">
                    <p className="text-sm text-mq-info">
                        Ready to begin real-time mental decoding. Ensure subject is properly connected before streaming.
                    </p>
                    <div className="flex flex-col gap-1 mt-2 text-xs font-mono text-gray-500 bg-gray-50 p-3 rounded-lg border border-gray-100">
                        <div className="flex justify-between">
                            <span>Mode:</span>
                            <span className="text-mq-charcoal font-semibold truncate ml-2">Static Betas / Timeseries</span>
                        </div>
                        <div className="flex justify-between">
                            <span>Task:</span>
                            <span className="text-mq-charcoal font-semibold truncate ml-2">Brain Captioning (COCO)</span>
                        </div>
                    </div>
                </div>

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
