import { motion } from 'framer-motion';

interface ConfidenceBarProps {
  confidence: number;
  label: string;
}

export function ConfidenceBar({ confidence, label }: ConfidenceBarProps) {
  const pct = Math.max(0, Math.min(100, Number((confidence * 100).toFixed(1))));

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-sm">
        <span className="text-muted-foreground">Confidence</span>
        <span className="font-semibold tabular-nums">{pct.toFixed(1)}%</span>
      </div>
      <div
        role="progressbar"
        aria-label={`${label} confidence`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pct)}
        className="h-2.5 w-full overflow-hidden rounded-full bg-secondary"
      >
        <motion.div
          className="h-full rounded-full bg-primary"
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.45, ease: 'easeOut' }}
        />
      </div>
    </div>
  );
}
