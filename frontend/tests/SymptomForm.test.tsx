import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import type { SymptomItem } from '@/api/types';
import { SymptomForm } from '@/components/SymptomForm';
import { EMPTY_SYMPTOMS_MESSAGE } from '@/lib/validation';

const SAMPLE_SYMPTOMS: SymptomItem[] = [
  { id: 'itching', display_name: 'Itching' },
  { id: 'skin_rash', display_name: 'Skin rash' },
  { id: 'nodal_skin_eruptions', display_name: 'Nodal skin eruptions' },
  { id: 'high_fever', display_name: 'High fever' },
  { id: 'chills', display_name: 'Chills' },
];

describe('SymptomForm', () => {
  it('shows exact empty error for empty, spaces-only, and commas-only submissions', async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();

    render(<SymptomForm availableSymptoms={[]} isLoading={false} onSubmitSymptoms={onSubmit} />);

    await user.click(screen.getByRole('button', { name: /check symptoms/i }));
    expect(await screen.findByText(EMPTY_SYMPTOMS_MESSAGE)).toBeInTheDocument();
    const input = screen.getByRole('combobox', { name: /describe your symptoms/i });
    expect(input).toHaveAttribute('aria-invalid', 'true');
    expect(onSubmit).not.toHaveBeenCalled();

    await user.type(input, '   ');
    await user.click(screen.getByRole('button', { name: /check symptoms/i }));
    expect(await screen.findByText(EMPTY_SYMPTOMS_MESSAGE)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();

    await user.clear(input);
    await user.type(input, ',,, ,');
    await user.click(screen.getByRole('button', { name: /check symptoms/i }));
    expect(await screen.findByText(EMPTY_SYMPTOMS_MESSAGE)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('supports WAI-ARIA combobox keyboard navigation, Enter selection without submit, and Escape', async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();

    render(
      <SymptomForm
        availableSymptoms={SAMPLE_SYMPTOMS}
        isLoading={false}
        onSubmitSymptoms={onSubmit}
      />,
    );

    const input = screen.getByRole('combobox', { name: /describe your symptoms/i });
    expect(input).toHaveAttribute('aria-expanded', 'false');
    expect(input).not.toHaveAttribute('aria-controls');
    expect(input).not.toHaveAttribute('aria-activedescendant');

    await user.type(input, 'sk');

    const listbox = screen.getByRole('listbox', { name: /symptom suggestions/i });
    const listboxId = listbox.getAttribute('id');
    expect(listboxId).toBeTruthy();
    expect(input).toHaveAttribute('aria-expanded', 'true');
    expect(input).toHaveAttribute('aria-controls', listboxId!);

    const options = screen.getAllByRole('option');
    expect(options.length).toBeGreaterThanOrEqual(1);
    expect(options[0]).toHaveAttribute('aria-selected', 'false');

    // ArrowDown highlights first option and updates aria-activedescendant to existing DOM id.
    await user.keyboard('{ArrowDown}');
    expect(options[0]).toHaveAttribute('aria-selected', 'true');
    const activeId = input.getAttribute('aria-activedescendant');
    expect(activeId).toBe(options[0].getAttribute('id'));
    expect(document.getElementById(activeId!)).toBe(options[0]);

    // ArrowUp wraps to the last option cleanly.
    await user.keyboard('{ArrowUp}');
    expect(options[options.length - 1]).toHaveAttribute('aria-selected', 'true');

    // Back to first option and select via Enter without submitting the form.
    await user.keyboard('{ArrowDown}{Enter}');
    expect(onSubmit).not.toHaveBeenCalled();
    expect((input as HTMLInputElement).value).toBe('Skin rash, ');
    expect(input).toHaveAttribute('aria-expanded', 'false');
    expect(input).not.toHaveAttribute('aria-activedescendant');

    // Typing another prefix then pressing Escape closes listbox without clearing text.
    await user.type(input, 'it');
    expect(screen.getByRole('listbox')).toBeInTheDocument();
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument();
    expect((input as HTMLInputElement).value).toBe('Skin rash, it');
  });

  it('prevents duplicate symptoms from quick-add chips and disables submit while loading', async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();

    const { rerender } = render(
      <SymptomForm
        availableSymptoms={SAMPLE_SYMPTOMS}
        isLoading={false}
        onSubmitSymptoms={onSubmit}
      />,
    );

    const itchingChip = screen.getByRole('button', { name: /itching/i });
    await user.click(itchingChip);
    await user.click(itchingChip); // second click must not duplicate
    await user.click(screen.getByRole('button', { name: /skin rash/i }));

    const input = screen.getByRole('combobox', {
      name: /describe your symptoms/i,
    }) as HTMLInputElement;
    expect(input.value).toBe('Itching, Skin rash');

    await user.click(screen.getByRole('button', { name: /check symptoms/i }));
    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith('Itching, Skin rash');
    });

    rerender(
      <SymptomForm
        availableSymptoms={SAMPLE_SYMPTOMS}
        isLoading={true}
        onSubmitSymptoms={onSubmit}
      />,
    );
    expect(screen.getByRole('button', { name: /checking symptoms/i })).toBeDisabled();
  });
});
