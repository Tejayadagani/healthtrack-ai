import { motion } from 'framer-motion';
import type { ConditionPrediction } from '@/api/types';
import { ConfidenceBar } from '@/components/ConfidenceBar';
import { Badge } from '@/components/ui/badge';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface ConditionCardProps {
  condition: ConditionPrediction;
  rank: number;
}

export function ConditionCard({ condition, rank }: ConditionCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25, delay: rank * 0.05 }}
    >
      <Card>
        <CardHeader className="pb-3">
          <div className="flex items-center justify-between gap-2">
            <CardTitle className="text-base sm:text-lg">
              <span className="mr-2 text-muted-foreground">#{rank + 1}</span>
              {condition.name}
            </CardTitle>
            <Badge variant={rank === 0 ? 'default' : 'secondary'}>
              {(condition.confidence * 100).toFixed(1)}%
            </Badge>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          <ConfidenceBar confidence={condition.confidence} label={condition.name} />
          <div>
            <p className="mb-1.5 text-xs font-medium uppercase tracking-wide text-muted-foreground">
              Why (contributing symptoms)
            </p>
            {condition.explanation.length > 0 ? (
              <div className="flex flex-wrap gap-1.5">
                {condition.explanation.map((item) => (
                  <Badge key={item} variant="outline">
                    {item}
                  </Badge>
                ))}
              </div>
            ) : (
              <p className="text-xs text-muted-foreground">
                Matched by overall baseline probability rather than direct symptom lift.
              </p>
            )}
          </div>
        </CardContent>
      </Card>
    </motion.div>
  );
}
