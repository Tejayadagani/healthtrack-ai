import { expect, test } from '@playwright/test';

const VIEWPORTS = [
  { name: 'mobile', width: 375, height: 812 },
  { name: 'tablet', width: 768, height: 1024 },
  { name: 'desktop', width: 1280, height: 800 },
];

test.describe('HealthTrack AI E2E', () => {
  test('1. shows exact validation error on empty submit', async ({ page }) => {
    await page.goto('/');
    await page.getByRole('button', { name: /check symptoms/i }).click();
    await expect(page.getByText('Please enter at least one symptom')).toBeVisible();
  });

  test('2. keyboard-only autocomplete, submit, save persistence across reload, and delete persistence', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => consoleErrors.push(err.message));

    await page.goto('/');
    const combobox = page.getByRole('combobox', { name: /describe your symptoms/i });
    await combobox.focus();

    // Select first symptom with ArrowDown + Enter (should NOT submit the form yet).
    await combobox.fill('itch');
    await expect(page.getByRole('listbox', { name: /symptom suggestions/i })).toBeVisible();
    await page.keyboard.press('ArrowDown');
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(/\/$/);
    await expect(combobox).toHaveValue('Itching, ');

    // Type second symptom, press Escape to dismiss dropdown, append third via typing, then submit.
    await page.keyboard.type('skin r');
    await expect(page.getByRole('listbox')).toBeVisible();
    await page.keyboard.press('ArrowDown');
    await page.keyboard.press('Enter');
    await page.keyboard.type('nodal');
    await expect(page.getByRole('listbox')).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(page.getByRole('listbox')).toBeHidden();
    await page.keyboard.press('Backspace');
    await page.keyboard.press('Backspace');
    await page.keyboard.press('Backspace');
    await page.keyboard.press('Backspace');
    await page.keyboard.press('Backspace');
    await page.keyboard.type('nodal skin eruptions');
    await page.keyboard.press('Enter');

    await expect(page).toHaveURL(/\/results/);
    await expect(page.getByText('Fungal infection').first()).toBeVisible();

    const percentageHeadings = page.locator('h2:has-text("#")');
    expect(await percentageHeadings.count()).toBeGreaterThanOrEqual(3);

    // Save result and verify Saved state persists across full page reload.
    await page.getByRole('button', { name: /save results/i }).click();
    await expect(page.getByRole('button', { name: /^saved$/i })).toBeDisabled();

    await page.reload();
    await expect(page.getByRole('button', { name: /^saved$/i })).toBeDisabled();
    await expect(page.getByText(/saved to your current session/i)).toBeVisible();

    // Navigate to Saved, verify persisted item, delete, and reload to confirm deletion persisted.
    await page.getByRole('link', { name: /^saved$/i }).click();
    await expect(page).toHaveURL(/\/saved/);
    await expect(page.getByText('Itching, Skin rash, nodal skin eruptions')).toBeVisible();

    await page
      .getByRole('button', {
        name: /delete saved result Itching, Skin rash, nodal skin eruptions/i,
      })
      .first()
      .click();
    await expect(page.getByText('Saved result deleted')).toBeVisible();

    await page.reload();
    await expect(page.getByText(/no saved results yet/i)).toBeVisible();
    expect(consoleErrors).toEqual([]);
  });

  test('3. handles network/server failure cleanly and recovers on Try again', async ({ page }) => {
    let failFirst = true;
    await page.route('**/api/predict', async (route) => {
      if (failFirst) {
        failFirst = false;
        await route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({
            detail: 'Unable to predict conditions at this time',
            error_code: 'prediction_unavailable',
          }),
        });
        return;
      }
      await route.continue();
    });

    await page.goto('/');
    await page
      .getByRole('combobox', { name: /describe your symptoms/i })
      .fill('itching, skin rash, nodal skin eruptions');
    await page.getByRole('button', { name: /check symptoms/i }).click();

    await expect(
      page.getByRole('alert').getByText('Unable to predict conditions at this time'),
    ).toBeVisible();
    await page.getByRole('button', { name: /try again/i }).click();
    await expect(page).toHaveURL(/\/results/);
    await expect(page.getByText('Fungal infection').first()).toBeVisible();
  });

  test('4. isolates saved results between separate browser contexts', async ({ browser }) => {
    const contextA = await browser.newContext();
    const contextB = await browser.newContext();
    const pageA = await contextA.newPage();
    const pageB = await contextB.newPage();

    try {
      await pageA.goto('/');
      await pageA
        .getByRole('combobox', { name: /describe your symptoms/i })
        .fill('itching, skin rash, nodal skin eruptions');
      await pageA.getByRole('button', { name: /check symptoms/i }).click();
      await expect(pageA).toHaveURL(/\/results/);
      await pageA.getByRole('button', { name: /save results/i }).click();
      await expect(pageA.getByRole('button', { name: /^saved$/i })).toBeDisabled();

      // Context B has no session cookie for Context A and must see an empty Saved list.
      await pageB.goto('/saved');
      await expect(pageB.getByText(/no saved results yet/i)).toBeVisible();

      // Clean up Context A record.
      await pageA.goto('/saved');
      await pageA
        .getByRole('button', {
          name: /delete saved result itching, skin rash, nodal skin eruptions/i,
        })
        .first()
        .click();
      await expect(pageA.getByText('Saved result deleted')).toBeVisible();
    } finally {
      await contextA.close();
      await contextB.close();
    }
  });

  for (const vp of VIEWPORTS) {
    test(`5. responsive layout (${vp.name} ${vp.width}x${vp.height}) has no horizontal overflow`, async ({
      page,
    }) => {
      const consoleErrors: string[] = [];
      page.on('console', (msg) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text());
      });
      page.on('pageerror', (err) => consoleErrors.push(err.message));

      await page.setViewportSize({ width: vp.width, height: vp.height });
      await page.goto('/');
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
      ).toBe(true);

      await page
        .getByRole('combobox', { name: /describe your symptoms/i })
        .fill('itching, skin rash, nodal skin eruptions');
      await page.getByRole('button', { name: /check symptoms/i }).click();
      await expect(page).toHaveURL(/\/results/);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
      ).toBe(true);

      await page.getByRole('link', { name: /^saved$/i }).click();
      await expect(page).toHaveURL(/\/saved/);
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
      ).toBe(true);
      expect(consoleErrors).toEqual([]);
    });
  }
});
