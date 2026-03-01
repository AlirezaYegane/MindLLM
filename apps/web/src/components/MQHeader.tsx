import Link from "next/link";
import Image from "next/image";
import { Search } from "lucide-react";

export default function MQHeader() {
    return (
        <header className="w-full flex flex-col">
            {/* Top Utility Bar */}
            <div className="w-full bg-mq-charcoal text-white text-xs py-2 px-6 flex justify-end gap-6 md:px-12 font-sans tracking-wide">
                <Link href="#" className="hover:underline opacity-90">Current students</Link>
                <Link href="#" className="hover:underline opacity-90">Staff</Link>
                <Link href="#" className="hover:underline opacity-90">Alumni</Link>
                <Link href="#" className="hover:underline opacity-90">Library</Link>
            </div>

            {/* Main Header */}
            <div className="w-full bg-white text-mq-charcoal py-4 px-6 md:px-12 flex items-center justify-between border-b border-gray-200">

                {/* Logo left */}
                <Link href="/" className="flex items-center gap-4">
                    <Image
                        src="/brand/mq-logo.svg"
                        alt="Macquarie University Logo"
                        width={180}
                        height={50}
                        className="w-auto h-12"
                    />
                    <div className="border-l border-gray-300 pl-4 ml-1">
                        <span className="font-sans font-bold text-xl tracking-tight text-mq-charcoal">MindLLM</span>
                    </div>
                </Link>

                {/* Navigation center/right */}
                <nav className="hidden md:flex items-center gap-8 font-semibold text-[14px] tracking-widest uppercase">
                    <Link href="/runs" className="text-mq-red font-bold hover:opacity-80 transition-opacity">Runs</Link>
                    <Link href="#" className="hover:text-mq-red transition-colors">Study</Link>
                    <Link href="#" className="hover:text-mq-red transition-colors">Research</Link>
                    <Link href="#" className="hover:text-mq-red transition-colors">Partner</Link>
                    <Link href="#" className="hover:text-mq-red transition-colors">About</Link>
                </nav>

                {/* Right utility */}
                <div className="flex items-center gap-4">
                    <button className="p-2 text-mq-charcoal hover:text-mq-red transition-colors" aria-label="Search">
                        <Search className="w-5 h-5" />
                    </button>
                </div>
            </div>
        </header>
    );
}
