export type RunSummary = {
    run_id: string;
    created_at: string;
    task: string | null;
    dataset: string | null;
    subject: string | null;
    mode: 'fmri_static' | 'fmri_timeseries' | null;
    checkpoint: string | null;
    status: 'done' | 'running' | 'failed' | 'unknown';
    kind?: string | null;
};

export type RunDetailPipeline = {
    encoder: string | null;
    llm: string | null;
    embedding_dim: number | null;
    seed: number | null;
};

export type RunDetailArtifacts = {
    metrics: string | null;
    samples: string | null;
    log: string | null;
    checkpoint: string | null;
};

export type RunDetail = {
    run: RunSummary;
    config: Record<string, any> | null;
    artifacts: RunDetailArtifacts;
    pipeline: RunDetailPipeline;
};

export type MetricsResponse = {
    final: Record<string, number | null>;
    curves: {
        train_loss?: { step: number; value: number }[];
        val_loss?: { step: number; value: number }[];
        eval_progress?: { step: number; value: number }[];
    };
    error?: string;
    warning?: string;
};

export type SampleItem = {
    stimulus_id: string | null;
    instruction: string | null;
    prediction: string;
    reference: string | null;
    confidence: number | null;
    explainability?: {
        regions_topk: { region: string; score: number }[];
    } | null;
};

export type SamplesResponse = {
    page: number;
    page_size: number;
    total: number;
    items: SampleItem[];
};

const BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000';

export async function getRuns(): Promise<{ runs: RunSummary[] }> {
    const res = await fetch(`${BASE_URL}/runs`, { cache: 'no-store' });
    if (!res.ok) throw new Error('Failed to fetch runs');
    return res.json();
}

export async function getRun(id: string): Promise<RunDetail> {
    const res = await fetch(`${BASE_URL}/runs/${id}`, { cache: 'no-store' });
    if (!res.ok) throw new Error('Failed to fetch run detail');
    return res.json();
}

export async function getMetrics(id: string): Promise<MetricsResponse> {
    const res = await fetch(`${BASE_URL}/runs/${id}/metrics`, { cache: 'no-store' });
    if (!res.ok) throw new Error('Failed to fetch metrics');
    return res.json();
}

export async function getSamples(id: string, page = 1, pageSize = 20): Promise<SamplesResponse> {
    const res = await fetch(`${BASE_URL}/runs/${id}/samples?page=${page}&page_size=${pageSize}`, { cache: 'no-store' });
    if (!res.ok) throw new Error('Failed to fetch samples');
    return res.json();
}

export function getStreamUrl(id: string): string {
    return `${BASE_URL}/runs/${id}/logs/stream`;
}

export type EvalStartRequest = {
    base_run_id: string;
    task: string;
    split: string;
    max_samples?: number;
    dataset_id?: string;
    dataset_root?: string;
    eval_mode?: string;
    eval_run_id?: string;
};

export async function startEval(req: EvalStartRequest): Promise<{ eval_run_id: string, job_id: string, status: string }> {
    const res = await fetch(`${BASE_URL}/eval/start`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(req),
    });
    if (!res.ok) throw new Error('Failed to start evaluation');
    return res.json();
}

export function getJobStreamUrl(jobId: string): string {
    return `${BASE_URL}/jobs/${jobId}/stream`;
}
