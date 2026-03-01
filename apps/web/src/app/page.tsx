import MQHeader from "@/components/MQHeader";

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

        {/* Cards Section */}
        <section className="grid grid-cols-1 md:grid-cols-3 gap-8">
          {/* Card: Session Setup */}
          <div className="bg-white rounded-2xl shadow-subtle p-6 flex flex-col h-72 border border-mq-sand-2">
            <h2 className="text-[1.125rem] font-semibold mb-4 text-mq-charcoal border-b border-mq-sand-2 pb-3">
              Session Setup
            </h2>
            <div className="flex-1 flex items-center justify-center text-mq-info/50 text-sm font-medium">
              [Setup Placeholder]
            </div>
          </div>

          {/* Card: Live Output */}
          <div className="bg-white rounded-2xl shadow-subtle p-6 flex flex-col h-72 border border-mq-sand-2">
            <h2 className="text-[1.125rem] font-semibold mb-4 text-mq-charcoal border-b border-mq-sand-2 pb-3">
              Live Output
            </h2>
            <div className="flex-1 flex items-center justify-center text-mq-info/50 text-sm font-medium">
              [Output Placeholder]
            </div>
          </div>

          {/* Card: Health & Logs */}
          <div className="bg-white rounded-2xl shadow-subtle p-6 flex flex-col h-72 border border-mq-sand-2">
            <h2 className="text-[1.125rem] font-semibold mb-4 text-mq-charcoal border-b border-mq-sand-2 pb-3">
              Health &amp; Logs
            </h2>
            <div className="flex-1 flex items-center justify-center text-mq-info/50 text-sm font-medium">
              [Logs Placeholder]
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
