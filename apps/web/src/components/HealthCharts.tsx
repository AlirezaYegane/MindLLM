import { Activity, Zap, BarChart } from "lucide-react";
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";

interface HealthDataPoint {
    time: string;
    latency: number;
    tokensPerSec: number;
    confidence: number;
}

interface HealthChartsProps {
    data: HealthDataPoint[];
}

export function HealthCharts({ data }: HealthChartsProps) {
    return (
        <div className="flex flex-col gap-6 h-full">
            {/* Chart 1: Latency */}
            <div className="bg-white rounded-[16px] shadow-subtle border border-mq-sand-2 flex flex-col flex-1 min-h-0">
                <div className="px-4 py-2 border-b border-gray-100 flex items-center justify-between bg-gray-50/50">
                    <div className="flex flex-col">
                        <span className="text-xs font-semibold text-mq-charcoal flex items-center gap-1.5"><Activity className="w-3.5 h-3.5 text-mq-info" />LATENCY (ms)</span>
                    </div>
                </div>
                <div className="flex-1 w-full pl-0 pt-2 pb-2 pr-4 h-[100px]">
                    <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={data} margin={{ top: 0, right: 0, left: -25, bottom: 0 }}>
                            <defs>
                                <linearGradient id="colorLatency" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#A6192E" stopOpacity={0.2} />
                                    <stop offset="95%" stopColor="#A6192E" stopOpacity={0} />
                                </linearGradient>
                            </defs>
                            <XAxis dataKey="time" hide />
                            <YAxis domain={['auto', 'auto']} tick={{ fontSize: 10, fill: '#888' }} axisLine={false} tickLine={false} />
                            <Tooltip labelStyle={{ color: '#000' }} contentStyle={{ borderRadius: '8px', fontSize: '12px', border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.1)' }} />
                            <Area type="monotone" dataKey="latency" stroke="#A6192E" strokeWidth={2} fillOpacity={1} fill="url(#colorLatency)" isAnimationActive={false} />
                        </AreaChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* Chart 2: Buffer Fill */}
            <div className="bg-white rounded-[16px] shadow-subtle border border-mq-sand-2 flex flex-col flex-1 min-h-0">
                <div className="px-4 py-2 border-b border-gray-100 flex items-center justify-between bg-gray-50/50">
                    <div className="flex flex-col">
                        <span className="text-xs font-semibold text-mq-charcoal flex items-center gap-1.5"><DatabaseIcon className="w-3.5 h-3.5 text-mq-info" />TOKENS / SEC</span>
                    </div>
                </div>
                <div className="flex-1 w-full pl-0 pt-2 pb-2 pr-4 h-[100px]">
                    <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={data} margin={{ top: 0, right: 0, left: -25, bottom: 0 }}>
                            <defs>
                                <linearGradient id="colorBuffer" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#415364" stopOpacity={0.2} />
                                    <stop offset="95%" stopColor="#415364" stopOpacity={0} />
                                </linearGradient>
                            </defs>
                            <XAxis dataKey="time" hide />
                            <YAxis domain={['auto', 'auto']} tick={{ fontSize: 10, fill: '#888' }} axisLine={false} tickLine={false} />
                            <Tooltip labelStyle={{ color: '#000' }} contentStyle={{ borderRadius: '8px', fontSize: '12px', border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.1)' }} />
                            <Area type="step" dataKey="tokensPerSec" stroke="#415364" strokeWidth={2} fillOpacity={1} fill="url(#colorBuffer)" isAnimationActive={false} />
                        </AreaChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* Chart 3: Confidence */}
            <div className="bg-white rounded-[16px] shadow-subtle border border-mq-sand-2 flex flex-col flex-1 min-h-0">
                <div className="px-4 py-2 border-b border-gray-100 flex items-center justify-between bg-gray-50/50">
                    <div className="flex flex-col">
                        <span className="text-xs font-semibold text-mq-charcoal flex items-center gap-1.5"><BarChart className="w-3.5 h-3.5 text-mq-info" />CONFIDENCE</span>
                    </div>
                </div>
                <div className="flex-1 w-full pl-0 pt-2 pb-2 pr-4 h-[100px]">
                    <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={data} margin={{ top: 0, right: 0, left: -25, bottom: 0 }}>
                            <defs>
                                <linearGradient id="colorConfidence" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="5%" stopColor="#009174" stopOpacity={0.2} />
                                    <stop offset="95%" stopColor="#009174" stopOpacity={0} />
                                </linearGradient>
                            </defs>
                            <XAxis dataKey="time" hide />
                            <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: '#888' }} axisLine={false} tickLine={false} />
                            <Tooltip labelStyle={{ color: '#000' }} contentStyle={{ borderRadius: '8px', fontSize: '12px', border: 'none', boxShadow: '0 4px 12px rgba(0,0,0,0.1)' }} />
                            <Area type="monotone" dataKey="confidence" stroke="#009174" strokeWidth={2} fillOpacity={1} fill="url(#colorConfidence)" isAnimationActive={false} />
                        </AreaChart>
                    </ResponsiveContainer>
                </div>
            </div>

        </div>
    );
}

const DatabaseIcon = ({ className }: { className?: string }) => (
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className={className}><ellipse cx="12" cy="5" rx="9" ry="3" /><path d="M3 5V19A9 3 0 0 0 21 19V5" /><path d="M3 12A9 3 0 0 0 21 12" /></svg>
);
