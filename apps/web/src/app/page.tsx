"use client";

import MQHeader from "@/components/MQHeader";
import dynamic from "next/dynamic";

const Skeleton = () => (
  <div className="flex flex-col gap-10 w-full animate-pulse">
    <div className="h-8 w-48 bg-gray-200 rounded-full"></div>
    <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
      <div className="h-64 bg-gray-100 border border-gray-200 rounded-[16px]"></div>
      <div className="h-64 bg-gray-100 border border-gray-200 rounded-[16px]"></div>
      <div className="h-64 bg-gray-100 border border-gray-200 rounded-[16px]"></div>
    </div>
    <div className="h-[600px] w-full bg-gray-100 border border-gray-200 rounded-[16px]"></div>
  </div>
);

const MissionControl = dynamic(() => import("@/components/MissionControl").then(m => m.MissionControl), {
  ssr: false,
  loading: () => <Skeleton />
});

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
    </div >
  );
}
