import MQHeader from "../../components/MQHeader";
import { Inter } from "next/font/google";

const inter = Inter({ subsets: ["latin"] });

export default function ResultsPage() {
    return (
        <div className={`min-h-screen bg-[#F5F5F0] font-sans flex flex-col ${inter.className}`}>
            <MQHeader />
            <main className="flex-1 max-w-[1400px] w-full mx-auto p-6 md:p-8 flex items-center justify-center">
                <div className="text-center">
                    <h1 className="text-3xl font-semibold text-mq-charcoal mb-4 tracking-tight">Results &amp; Compare</h1>
                    <p className="text-mq-info text-lg">Coming soon</p>
                </div>
            </main>
        </div>
    );
}
