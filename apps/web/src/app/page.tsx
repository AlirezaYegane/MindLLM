import MQHeader from "@/components/MQHeader";
import { MissionControl } from "@/components/MissionControl";

export default function Home() {
  return (
    <div className="min-h-screen flex flex-col">
      <MQHeader />

      <main className="flex-1 w-full max-w-7xl mx-auto px-6 py-12 flex flex-col gap-10">
        {/* Hero Section */}
        <section className="flex flex-col gap-3">
          <h1 className="text-4xl md:text-[40px] leading-tight text-mq-red font-semibold tracking-tight">
            MindLLM Live Session
          </h1>
          <p className="font-serif text-xl md:text-[22px] text-mq-info">
            Stream brain signals and generate text in real time.
          </p>
        </section>

        {/* Mission Control Panel */}
        <section className="w-full">
          <MissionControl />
        </section>
      </main>
    </div>
  );
}
