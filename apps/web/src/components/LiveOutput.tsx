import { History, FileText } from "lucide-react";

interface LiveOutputProps {
    outputBuffer: string;
    history: string[];
    instruction: string;
    referenceGT: string;
}

export function LiveOutput({ outputBuffer, history, instruction, referenceGT }: LiveOutputProps) {
    return (
        <div className="flex flex-col gap-6 h-full">
            {/* Main console panel */}
            <div className="bg-white rounded-[16px] shadow-subtle border border-mq-sand-2 flex flex-col h-[60%] overflow-hidden">
                <div className="px-4 py-3 border-b border-gray-100 flex items-center gap-2 bg-gray-50/50">
                    <FileText className="w-4 h-4 text-mq-info" />
                    <h3 className="font-semibold text-sm text-mq-charcoal tracking-wide">STREAMING DECODE</h3>
                </div>

                <div className="p-4 bg-white border-b border-gray-100 flex flex-col gap-2">
                    <div className="flex flex-col">
                        <span className="text-[10px] uppercase font-bold text-gray-400 tracking-wider">Instruction / Question</span>
                        <span className="text-sm text-mq-charcoal font-medium">{instruction || "(No instruction provided)"}</span>
                    </div>
                </div>

                <div className="p-5 flex-1 overflow-y-auto bg-[#faf9f7] font-serif text-lg md:text-xl text-mq-charcoal leading-relaxed whitespace-pre-wrap">
                    {outputBuffer || <span className="text-gray-400 italic">Waiting for signal...</span>}
                    {outputBuffer && <span className="inline-block w-2 h-5 bg-mq-red animate-pulse align-middle ml-1 -mt-1" />}
                </div>

                <div className="p-4 bg-gray-50 border-t border-gray-100 flex flex-col gap-1">
                    <span className="text-[10px] uppercase font-bold text-gray-400 tracking-wider">Reference (GT)</span>
                    <span className="text-sm font-serif text-mq-info italic">&quot;{referenceGT}&quot;</span>
                </div>

                {/* Provenance Strip */}
                <div className="bg-gray-100 text-[10px] text-mq-info px-4 py-2 flex justify-between tracking-wide font-mono">
                    <span>RUN_ID: mllm_live_0492</span>
                    <span>TASK: captioning</span>
                    <span>SUBJECT: sub_01</span>
                    <span>MODE: fMRI_static</span>
                </div>
            </div>

            {/* History panel */}
            <div className="bg-white rounded-[16px] shadow-subtle border border-mq-sand-2 flex flex-col h-[40%] overflow-hidden">
                <div className="px-4 py-3 border-b border-gray-100 flex items-center justify-between bg-gray-50/50">
                    <div className="flex items-center gap-2">
                        <History className="w-4 h-4 text-mq-info" />
                        <h3 className="font-semibold text-sm text-mq-charcoal tracking-wide">DECODE HISTORY</h3>
                    </div>
                </div>
                <div className="flex-1 overflow-y-auto w-full p-2">
                    <table className="w-full text-left text-sm">
                        <tbody className="divide-y divide-gray-100">
                            {history.map((sentence, idx) => (
                                <tr key={idx} className="hover:bg-gray-50 transition-colors group cursor-pointer text-mq-charcoal">
                                    <td className="py-3 px-3 w-12 text-gray-400 font-mono text-xs group-hover:text-mq-red">{history.length - idx}</td>
                                    <td className="py-3 pr-3 italic">&quot;{sentence}&quot;</td>
                                    <td className="py-3 pr-3 text-right">
                                        <span className="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold bg-mq-success/10 text-mq-success">
                                            {(Math.random() * (0.99 - 0.75) + 0.75).toFixed(2)}
                                        </span>
                                    </td>
                                </tr>
                            ))}
                            {history.length === 0 && (
                                <tr>
                                    <td className="py-6 px-3 text-center text-gray-400 italic" colSpan={3}>
                                        No history blocks yet.
                                    </td>
                                </tr>
                            )}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    );
}
