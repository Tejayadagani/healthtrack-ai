import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { ConditionCard } from '@/components/ConditionCard';

describe('ConditionCard', () => {
  it('renders condition name, formatted percentage, and contributing symptoms', () => {
    render(
      <ConditionCard
        rank={0}
        condition={{
          name: 'Fungal infection',
          confidence: 0.9096,
          explanation: ['Nodal skin eruptions', 'Itching'],
        }}
      />,
    );

    expect(screen.getByText('Fungal infection')).toBeInTheDocument();
    expect(screen.getAllByText('91.0%').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Nodal skin eruptions')).toBeInTheDocument();
    expect(screen.getByText('Itching')).toBeInTheDocument();
  });
});
