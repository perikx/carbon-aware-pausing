from __future__ import annotations

import random
import unittest
from itertools import combinations, product

from prototype.scheduler_model import (
    CarbonInterval,
    CheckpointOverhead,
    InfeasibleScheduleError,
    OverheadItem,
    Segment,
    TrainingJob,
    evaluate_schedule,
    lowest_fixed_window_mean_start,
    robust_break_even_lower_bound,
    schedule_checkpoint_aware,
    schedule_fixed_window_start_only,
    schedule_immediate,
    schedule_start_only,
)


class ImmediateSchedulingTests(unittest.TestCase):
    def test_immediate_execution_starts_at_release_and_accounts_for_energy_profile(self) -> None:
        job = TrainingJob(
            segments=(Segment("training", (2.0, 0.5)),),
            release_slot=1,
            deadline_slot=4,
        )

        schedule = schedule_immediate(job, (999.0, 100.0, 300.0, 999.0))

        self.assertEqual(schedule.segment_starts, (1,))
        self.assertEqual(schedule.completion_slot, 3)
        self.assertAlmostEqual(schedule.work_emissions_g, 350.0)
        self.assertAlmostEqual(schedule.total_emissions_g, 350.0)


class StartOnlySchedulingTests(unittest.TestCase):
    def test_job_specific_cross_correlation_beats_a_fixed_six_slot_mean(self) -> None:
        # The first two slots are ideal for this short, front-loaded job, even
        # though the lowest unweighted six-slot carbon window starts at slot 6.
        carbon = (10.0, 10.0, 100.0, 100.0, 100.0, 100.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0)
        job = TrainingJob(
            segments=(Segment("short-variable-job", (2.0, 0.1)),),
            release_slot=0,
            deadline_slot=12,
        )

        fixed_window_start = lowest_fixed_window_mean_start(
            carbon,
            window_slots=6,
            release_slot=job.release_slot,
            latest_start_slot=6,
        )
        fixed_window = schedule_fixed_window_start_only(
            job,
            carbon,
            window_slots=6,
        )
        optimized = schedule_start_only(job, carbon)

        self.assertEqual(fixed_window_start, 6)
        self.assertEqual(fixed_window.segment_starts, (6,))
        self.assertEqual(optimized.segment_starts, (0,))
        self.assertAlmostEqual(optimized.total_emissions_g, 21.0)
        fixed_window_job_emissions = 2.0 * carbon[6] + 0.1 * carbon[7]
        self.assertAlmostEqual(fixed_window_job_emissions, 105.0)
        self.assertAlmostEqual(fixed_window.total_emissions_g, 105.0)
        self.assertLess(optimized.total_emissions_g, fixed_window_job_emissions)

    def test_start_only_ranks_by_energy_weighted_not_unweighted_carbon(self) -> None:
        """Section 8.2: the score is sum_k e_k c_(s+k), not a window mean."""

        carbon = (10.0, 100.0, 50.0, 50.0)
        job = TrainingJob(
            segments=(Segment("front-loaded", (2.0, 0.1)),),
            release_slot=0,
            deadline_slot=4,
        )

        schedule = schedule_start_only(job, carbon)

        unweighted_choice = min(range(3), key=lambda s: (carbon[s] + carbon[s + 1], s))
        self.assertEqual(unweighted_choice, 2)
        self.assertAlmostEqual(2.0 * carbon[2] + 0.1 * carbon[3], 105.0)
        self.assertEqual(schedule.segment_starts, (0,))
        self.assertAlmostEqual(schedule.total_emissions_g, 30.0)

    def test_start_only_may_start_exactly_at_the_latest_feasible_slot(self) -> None:
        carbon = (100.0, 100.0, 100.0, 1.0, 1.0)
        job = TrainingJob(
            segments=(Segment("a", (1.0,)), Segment("b", (1.0,))),
            release_slot=0,
            deadline_slot=5,
        )

        schedule = schedule_start_only(job, carbon)

        self.assertEqual(schedule.segment_starts, (3, 4))
        self.assertEqual(schedule.completion_slot, job.deadline_slot)
        self.assertAlmostEqual(schedule.total_emissions_g, 2.0)
        self.assertEqual(schedule.paused_boundaries, ())
        self.assertAlmostEqual(schedule.overhead_energy_kwh, 0.0)
        self.assertAlmostEqual(schedule.total_energy_kwh, 2.0)

    def test_fixed_window_may_extend_beyond_the_job_deadline(self) -> None:
        """The deadline constrains completion, not the forecast scoring horizon."""

        carbon = (100.0, 100.0, 1.0, 0.0, 0.0, 0.0)
        job = TrainingJob(
            segments=(Segment("short-job", (1.0,)),),
            release_slot=0,
            deadline_slot=3,
        )

        schedule = schedule_fixed_window_start_only(
            job,
            carbon,
            window_slots=4,
        )

        self.assertEqual(schedule.segment_starts, (2,))
        self.assertEqual(schedule.completion_slot, job.deadline_slot)
        self.assertAlmostEqual(schedule.total_emissions_g, 1.0)


class CheckpointAwareSchedulingTests(unittest.TestCase):
    def test_three_segment_dp_matches_an_independent_cost_function(self) -> None:
        """Check 2,916 cases without calling evaluate_schedule for the oracle."""

        job = TrainingJob(
            segments=(
                Segment("part-1", (1.0,)),
                Segment("part-2", (1.0,)),
                Segment("part-3", (1.0,)),
            ),
            release_slot=0,
            deadline_slot=6,
        )
        overheads = (
            CheckpointOverhead(),
            CheckpointOverhead(checkpoint_energy_kwh=(0.2,)),
            CheckpointOverhead(restore_energy_kwh=(0.1,)),
            CheckpointOverhead(
                checkpoint_energy_kwh=(0.2,),
                restore_energy_kwh=(0.1,),
            ),
        )

        def independent_cost(
            carbon: tuple[float, ...],
            starts: tuple[int, int, int],
            overhead: CheckpointOverhead,
        ) -> float | None:
            cost = sum(carbon[start] for start in starts)
            for previous_start, next_start in zip(
                starts[:-1], starts[1:], strict=True
            ):
                previous_end = previous_start + 1
                if next_start == previous_end:
                    continue
                if next_start < previous_end + overhead.duration_slots:
                    return None
                cost += sum(
                    energy * carbon[previous_end + offset]
                    for offset, energy in enumerate(overhead.checkpoint_energy_kwh)
                )
                restore_start = next_start - len(overhead.restore_energy_kwh)
                cost += sum(
                    energy * carbon[restore_start + offset]
                    for offset, energy in enumerate(overhead.restore_energy_kwh)
                )
            return cost

        for overhead in overheads:
            for carbon in product((0.0, 100.0, 500.0), repeat=6):
                feasible_costs = [
                    cost
                    for starts in combinations(range(6), 3)
                    if (cost := independent_cost(carbon, starts, overhead)) is not None
                ]
                optimized = schedule_checkpoint_aware(job, carbon, overhead)
                self.assertAlmostEqual(optimized.total_emissions_g, min(feasible_costs))

    def test_release_offset_single_segment_and_completion_at_deadline(self) -> None:
        job = TrainingJob(
            segments=(Segment("only", (2.0, 1.0)),),
            release_slot=2,
            deadline_slot=4,
        )
        carbon = (999.0, 999.0, 10.0, 20.0)

        schedule = schedule_checkpoint_aware(job, carbon)

        self.assertEqual(schedule.segment_starts, (2,))
        self.assertEqual(schedule.completion_slot, job.deadline_slot)
        self.assertAlmostEqual(schedule.total_emissions_g, 40.0)

    def test_checkpoint_dp_matches_bruteforce_and_weakly_dominates_start_only(self) -> None:
        """Exhaust a small trace space independently of the DP implementation."""

        overhead = CheckpointOverhead(
            checkpoint_energy_kwh=(0.2,),
            restore_energy_kwh=(0.1,),
        )
        job = TrainingJob(
            segments=(Segment("part-1", (1.0,)), Segment("part-2", (1.0,))),
            release_slot=0,
            deadline_slot=5,
        )

        for carbon in product((0.0, 100.0, 500.0), repeat=5):
            optimized = schedule_checkpoint_aware(job, carbon, overhead)
            start_only = schedule_start_only(job, carbon)

            explicit_costs: list[float] = []
            for first_start in range(job.release_slot, job.deadline_slot):
                for second_start in range(first_start + 1, job.deadline_slot):
                    try:
                        explicit = evaluate_schedule(
                            job,
                            carbon,
                            (first_start, second_start),
                            overhead,
                        )
                    except InfeasibleScheduleError:
                        continue
                    explicit_costs.append(explicit.total_emissions_g)

            self.assertTrue(explicit_costs)
            self.assertAlmostEqual(optimized.total_emissions_g, min(explicit_costs))
            self.assertLessEqual(
                optimized.total_emissions_g,
                start_only.total_emissions_g,
            )

    def test_zero_overhead_checkpoint_dp_is_weakly_better_than_start_only(self) -> None:
        carbon = (100.0, 1_000.0, 100.0)
        job = TrainingJob(
            segments=(Segment("before-checkpoint", (1.0,)), Segment("after-checkpoint", (1.0,))),
            release_slot=0,
            deadline_slot=3,
        )

        start_only = schedule_start_only(job, carbon)
        checkpoint_aware = schedule_checkpoint_aware(job, carbon, CheckpointOverhead())

        self.assertAlmostEqual(start_only.total_emissions_g, 1_100.0)
        self.assertEqual(checkpoint_aware.segment_starts, (0, 2))
        self.assertAlmostEqual(checkpoint_aware.total_emissions_g, 200.0)
        self.assertLessEqual(checkpoint_aware.total_emissions_g, start_only.total_emissions_g)

    def test_positive_overhead_can_make_an_ungated_pause_worse(self) -> None:
        carbon = (100.0, 200.0, 200.0, 100.0)
        job = TrainingJob(
            segments=(Segment("part-1", (1.0,)), Segment("part-2", (1.0,))),
            release_slot=0,
            deadline_slot=4,
        )
        overhead = CheckpointOverhead(
            checkpoint_energy_kwh=(1.0,),
            restore_energy_kwh=(1.0,),
        )

        start_only = schedule_start_only(job, carbon)
        forced_ungated_pause = evaluate_schedule(job, carbon, (0, 3), overhead)
        optimized = schedule_checkpoint_aware(job, carbon, overhead)

        self.assertAlmostEqual(start_only.total_emissions_g, 300.0)
        self.assertAlmostEqual(forced_ungated_pause.work_emissions_g, 200.0)
        self.assertAlmostEqual(forced_ungated_pause.overhead_emissions_g, 400.0)
        self.assertAlmostEqual(forced_ungated_pause.total_emissions_g, 600.0)
        self.assertAlmostEqual(forced_ungated_pause.overhead_energy_kwh, 2.0)
        self.assertAlmostEqual(forced_ungated_pause.total_energy_kwh, 4.0)
        self.assertGreater(
            forced_ungated_pause.total_emissions_g,
            start_only.total_emissions_g,
        )
        self.assertAlmostEqual(optimized.total_emissions_g, 300.0)

    def test_checkpoint_dp_uses_and_accounts_for_positive_overhead_when_still_beneficial(self) -> None:
        carbon = (100.0, 1_000.0, 1_000.0, 100.0, 1_000.0)
        job = TrainingJob(
            segments=(Segment("part-1", (1.0,)), Segment("part-2", (1.0,))),
            release_slot=0,
            deadline_slot=5,
        )
        overhead = CheckpointOverhead(
            checkpoint_energy_kwh=(0.01,),
            restore_energy_kwh=(0.01,),
        )

        start_only = schedule_start_only(job, carbon)
        optimized = schedule_checkpoint_aware(job, carbon, overhead)

        self.assertAlmostEqual(start_only.total_emissions_g, 1_100.0)
        self.assertEqual(optimized.segment_starts, (0, 3))
        self.assertEqual(optimized.paused_boundaries, (0,))
        self.assertAlmostEqual(optimized.work_emissions_g, 200.0)
        self.assertAlmostEqual(optimized.overhead_emissions_g, 20.0)
        self.assertAlmostEqual(optimized.total_emissions_g, 220.0)
        self.assertAlmostEqual(optimized.work_energy_kwh, 2.0)
        self.assertAlmostEqual(optimized.overhead_energy_kwh, 0.02)
        self.assertAlmostEqual(optimized.idle_energy_kwh, 0.0)
        self.assertAlmostEqual(optimized.total_energy_kwh, 2.02)

    def test_checkpoint_dp_never_uses_carbon_slots_after_the_absolute_deadline(self) -> None:
        carbon = (500.0, 500.0, 10.0, 10.0)
        job = TrainingJob(
            segments=(Segment("part-1", (1.0,)), Segment("part-2", (1.0,))),
            release_slot=0,
            deadline_slot=3,
        )

        schedule = schedule_checkpoint_aware(job, carbon)

        self.assertLessEqual(schedule.completion_slot, job.deadline_slot)
        self.assertAlmostEqual(schedule.total_emissions_g, 510.0)
        self.assertNotEqual(schedule.total_emissions_g, 20.0)

        impossible = TrainingJob(
            segments=(Segment("too-long", (1.0, 1.0, 1.0)),),
            release_slot=0,
            deadline_slot=2,
        )
        with self.assertRaises(InfeasibleScheduleError):
            schedule_checkpoint_aware(impossible, carbon)

    def test_randomized_dp_matches_bruteforce_with_release_budget_min_run_and_idle(self) -> None:
        """Release > 0, up to five segments, pause budget, Min-Run and idle.

        The oracle enumerates every ordered placement and prices it without
        any helper of the model under test.
        """

        def placements(durations, release, deadline):
            def rec(index, earliest):
                if index == len(durations):
                    yield ()
                    return
                rest = sum(durations[index + 1 :])
                for start in range(earliest, deadline - durations[index] - rest + 1):
                    for tail in rec(index + 1, start + durations[index]):
                        yield (start,) + tail

            yield from rec(0, release)

        def independent_cost(energies, carbon, starts, ck, rs, release, idle, max_pauses, min_run):
            total = 0.0
            pauses = 0
            run = 0
            for index, (energy, start) in enumerate(zip(energies, starts)):
                if index:
                    previous_end = starts[index - 1] + len(energies[index - 1])
                    if start > previous_end:
                        if start - previous_end < len(ck) + len(rs) or run < min_run:
                            return None
                        pauses += 1
                        run = 0
                        total += sum(x * carbon[previous_end + k] for k, x in enumerate(ck))
                        total += sum(
                            x * carbon[start - len(rs) + k] for k, x in enumerate(rs)
                        )
                run += len(energy)
                total += sum(x * carbon[start + k] for k, x in enumerate(energy))
            if max_pauses is not None and pauses > max_pauses:
                return None
            completion = starts[-1] + len(energies[-1])
            return total + idle * sum(carbon[release:completion])

        rng = random.Random(20261013)
        for _ in range(1_500):
            durations = [rng.randint(1, 3) for _ in range(rng.randint(2, 5))]
            energies = [
                tuple(rng.choice((0.0, 0.3, 1.0, 2.5)) for _ in range(d)) for d in durations
            ]
            release = rng.randint(1, 3)
            deadline = release + sum(durations) + rng.randint(0, 4)
            carbon = tuple(
                float(rng.choice((0, 1, 10, 50, 100, 400, 900)))
                for _ in range(deadline + rng.randint(0, 2))
            )
            ck = tuple(rng.choice((0.0, 0.1, 0.7)) for _ in range(rng.randint(0, 2)))
            rs = tuple(rng.choice((0.0, 0.2, 0.5)) for _ in range(rng.randint(0, 2)))
            idle = rng.choice((0.0, 0.25, 0.4))
            max_pauses = rng.choice((None, 0, 1, 2))
            min_run = rng.choice((0, 1, 2, 3))
            job = TrainingJob(
                tuple(Segment(f"s{i}", e) for i, e in enumerate(energies)),
                release_slot=release,
                deadline_slot=deadline,
            )
            overhead = CheckpointOverhead(checkpoint_energy_kwh=ck, restore_energy_kwh=rs)

            best = min(
                cost
                for starts in placements(durations, release, deadline)
                if (
                    cost := independent_cost(
                        energies, carbon, starts, ck, rs, release, idle, max_pauses, min_run
                    )
                )
                is not None
            )
            optimized = schedule_checkpoint_aware(
                job,
                carbon,
                overhead,
                max_pauses=max_pauses,
                min_run_slots=min_run,
                idle_energy_kwh_per_slot=idle,
            )
            replayed = independent_cost(
                energies,
                carbon,
                optimized.segment_starts,
                ck,
                rs,
                release,
                idle,
                max_pauses,
                min_run,
            )

            self.assertIsNotNone(replayed)
            self.assertAlmostEqual(optimized.total_emissions_g, best)
            self.assertAlmostEqual(replayed, best)
            self.assertGreaterEqual(optimized.segment_starts[0], release)
            self.assertLessEqual(optimized.completion_slot, deadline)
            if max_pauses == 0:
                start_only = schedule_start_only(
                    job, carbon, idle_energy_kwh_per_slot=idle
                )
                self.assertAlmostEqual(optimized.total_emissions_g, start_only.total_emissions_g)

    def test_pause_budget_needs_the_pause_count_in_the_dp_state(self) -> None:
        """Counterexample from the 2026-10-13 review (zero transition cost).

        A state F(i,t) without the pause count keeps only the cheapest prefix
        per end slot, e.g. (0, 2) with one pause, and then cannot pause again;
        it returns 15 g although (2, 3, 5) meets the budget with 14 g.
        """

        carbon = (1.0, 50.0, 7.0, 7.0, 20.0, 0.0)
        job = TrainingJob(
            segments=tuple(Segment(f"part-{i}", (1.0,)) for i in range(3)),
            release_slot=0,
            deadline_slot=6,
        )

        unlimited = schedule_checkpoint_aware(job, carbon)
        one_pause = schedule_checkpoint_aware(job, carbon, max_pauses=1)
        no_pause = schedule_checkpoint_aware(job, carbon, max_pauses=0)

        self.assertEqual(unlimited.segment_starts, (0, 2, 5))
        self.assertAlmostEqual(unlimited.total_emissions_g, 8.0)
        self.assertEqual(len(unlimited.paused_boundaries), 2)
        self.assertEqual(one_pause.segment_starts, (2, 3, 5))
        self.assertAlmostEqual(one_pause.total_emissions_g, 14.0)
        self.assertEqual(len(one_pause.paused_boundaries), 1)
        self.assertEqual(no_pause.segment_starts, schedule_start_only(job, carbon).segment_starts)
        self.assertAlmostEqual(no_pause.total_emissions_g, 27.0)
        with self.assertRaises(ValueError):
            schedule_checkpoint_aware(job, carbon, max_pauses=-1)

    def test_min_run_forbids_a_pause_after_too_little_contiguous_work(self) -> None:
        carbon = (0.0, 100.0, 10.0, 0.0, 100.0)
        job = TrainingJob(
            segments=tuple(Segment(f"part-{i}", (1.0,)) for i in range(3)),
            release_slot=0,
            deadline_slot=5,
        )

        free = schedule_checkpoint_aware(job, carbon)
        min_run_two = schedule_checkpoint_aware(job, carbon, min_run_slots=2)
        start_only = schedule_start_only(job, carbon)

        self.assertEqual(free.segment_starts, (0, 2, 3))
        self.assertAlmostEqual(free.total_emissions_g, 10.0)
        # Only a pause after two contiguous slots is admissible; the final run
        # after the last resume is unconstrained because the job completes.
        self.assertEqual(min_run_two.segment_starts, (0, 1, 3))
        self.assertEqual(min_run_two.paused_boundaries, (1,))
        self.assertAlmostEqual(min_run_two.total_emissions_g, 100.0)
        self.assertAlmostEqual(start_only.total_emissions_g, 110.0)
        with self.assertRaises(ValueError):
            schedule_checkpoint_aware(job, carbon, min_run_slots=-1)

    def test_explicit_pause_requires_slots_for_checkpoint_and_restore(self) -> None:
        job = TrainingJob(
            segments=(Segment("part-1", (1.0,)), Segment("part-2", (1.0,))),
            release_slot=0,
            deadline_slot=3,
        )
        overhead = CheckpointOverhead(
            checkpoint_energy_kwh=(0.1,),
            restore_energy_kwh=(0.1,),
        )

        with self.assertRaises(InfeasibleScheduleError):
            evaluate_schedule(job, (100.0, 100.0, 100.0), (0, 2), overhead)


class IdleAccountingTests(unittest.TestCase):
    def test_whole_node_mode_charges_initial_wait_and_pauses_alike(self) -> None:
        """Counterexample B5 of the 2026-10-13 review.

        Two 1-slot segments draw 1 kWh whole-node per work slot; the node idles
        at 0.4 kWh per slot, so the attributable increment is 0.6 kWh.
        """

        carbon = (10.0, 600.0, 300.0, 100.0, 600.0)
        idle = 0.4
        job = TrainingJob(
            segments=(Segment("a", (1.0 - idle,)), Segment("b", (1.0 - idle,))),
            release_slot=0,
            deadline_slot=5,
        )

        # The former objective: whole-node work energy, idle only inside pauses
        # and none for the initial wait.  It prefers start-only (400 < 470).
        def pause_only_idle(starts: tuple[int, int]) -> float:
            gap = range(starts[0] + 1, starts[1])
            return sum(carbon[s] for s in starts) + idle * sum(carbon[t] for t in gap)

        self.assertAlmostEqual(pause_only_idle((2, 3)), 400.0)
        self.assertAlmostEqual(pause_only_idle((0, 3)), 470.0)

        late_start = evaluate_schedule(job, carbon, (2, 3), idle_energy_kwh_per_slot=idle)
        pause_plan = evaluate_schedule(job, carbon, (0, 3), idle_energy_kwh_per_slot=idle)
        optimized = schedule_checkpoint_aware(job, carbon, idle_energy_kwh_per_slot=idle)
        start_only = schedule_start_only(job, carbon, idle_energy_kwh_per_slot=idle)
        immediate = schedule_immediate(job, carbon, idle_energy_kwh_per_slot=idle)

        self.assertAlmostEqual(late_start.idle_emissions_g, 0.4 * (10 + 600 + 300 + 100))
        self.assertAlmostEqual(late_start.total_emissions_g, 644.0)
        self.assertAlmostEqual(pause_plan.total_emissions_g, 470.0)
        self.assertEqual(optimized.segment_starts, (0, 3))
        self.assertAlmostEqual(optimized.total_emissions_g, 470.0)
        self.assertAlmostEqual(optimized.idle_energy_kwh, 1.6)
        self.assertAlmostEqual(optimized.total_energy_kwh, 2.8)
        # Whole-node start-only no longer waits for the cleaner slots 2 and 3.
        self.assertEqual(start_only.segment_starts, (0, 1))
        self.assertAlmostEqual(start_only.total_emissions_g, 610.0)
        self.assertAlmostEqual(immediate.total_emissions_g, 610.0)
        self.assertLess(optimized.total_emissions_g, start_only.total_emissions_g)

    def test_attributable_mode_is_the_default_and_charges_no_idle(self) -> None:
        carbon = (10.0, 600.0, 300.0, 100.0, 600.0)
        job = TrainingJob(
            segments=(Segment("a", (0.6,)), Segment("b", (0.6,))),
            release_slot=0,
            deadline_slot=5,
        )

        for schedule in (
            schedule_immediate(job, carbon),
            schedule_start_only(job, carbon),
            schedule_fixed_window_start_only(job, carbon, window_slots=2),
            schedule_checkpoint_aware(job, carbon),
        ):
            self.assertEqual(schedule.idle_energy_kwh, 0.0)
            self.assertEqual(schedule.idle_emissions_g, 0.0)
        self.assertAlmostEqual(schedule_start_only(job, carbon).total_emissions_g, 240.0)
        with self.assertRaises(ValueError):
            schedule_immediate(job, carbon, idle_energy_kwh_per_slot=-0.1)


class RobustBreakEvenTests(unittest.TestCase):
    def test_robust_gate_rejects_nominal_savings_that_uncertainty_cannot_guarantee(self) -> None:
        result = robust_break_even_lower_bound(
            shifted_energy_kwh=(1.0,),
            source_carbon=(CarbonInterval(400.0, 100.0),),
            destination_carbon=(CarbonInterval(250.0, 100.0),),
            overhead_items=(
                OverheadItem(
                    "checkpoint-and-restore",
                    energy_kwh=0.1,
                    carbon=CarbonInterval(300.0, 50.0),
                ),
            ),
        )

        self.assertAlmostEqual(result.nominal_work_savings_g, 150.0)
        self.assertAlmostEqual(result.work_savings_lower_bound_g, -50.0)
        self.assertAlmostEqual(result.overhead_upper_bound_g, 35.0)
        self.assertAlmostEqual(result.net_benefit_lower_bound_g, -85.0)
        self.assertFalse(result.should_pause)

    def test_robust_gate_accepts_only_a_strictly_positive_worst_case_benefit(self) -> None:
        result = robust_break_even_lower_bound(
            shifted_energy_kwh=(1.0,),
            source_carbon=(CarbonInterval(500.0, 10.0),),
            destination_carbon=(CarbonInterval(200.0, 10.0),),
            overhead_items=(
                OverheadItem(
                    "checkpoint",
                    energy_kwh=0.1,
                    carbon=CarbonInterval(100.0, 0.0),
                ),
            ),
        )

        self.assertAlmostEqual(result.net_benefit_lower_bound_g, 270.0)
        self.assertTrue(result.should_pause)

    def test_robust_gate_rejects_a_lower_bound_of_exactly_zero(self) -> None:
        result = robust_break_even_lower_bound(
            shifted_energy_kwh=(1.0,),
            source_carbon=(CarbonInterval(300.0, 0.0),),
            destination_carbon=(CarbonInterval(200.0, 0.0),),
            overhead_items=(
                OverheadItem("checkpoint", energy_kwh=1.0, carbon=CarbonInterval(100.0, 0.0)),
            ),
        )

        self.assertAlmostEqual(result.net_benefit_lower_bound_g, 0.0)
        self.assertFalse(result.should_pause)

    def test_robust_gate_margin_must_be_strictly_exceeded(self) -> None:
        arguments = dict(
            shifted_energy_kwh=(1.0,),
            source_carbon=(CarbonInterval(500.0, 10.0),),
            destination_carbon=(CarbonInterval(200.0, 10.0),),
            overhead_items=(
                OverheadItem("checkpoint", energy_kwh=0.1, carbon=CarbonInterval(100.0, 0.0)),
            ),
        )

        at_margin = robust_break_even_lower_bound(**arguments, margin_g=270.0)
        below_margin = robust_break_even_lower_bound(**arguments, margin_g=269.5)

        self.assertAlmostEqual(at_margin.net_benefit_lower_bound_g, 270.0)
        self.assertFalse(at_margin.should_pause)
        self.assertTrue(below_margin.should_pause)
        self.assertAlmostEqual(below_margin.margin_g, 269.5)
        with self.assertRaises(ValueError):
            robust_break_even_lower_bound(**arguments, margin_g=-1.0)

    def test_carbon_interval_lower_bound_is_clipped_at_zero(self) -> None:
        interval = CarbonInterval(50.0, 100.0)
        self.assertEqual(interval.lower_g_per_kwh, 0.0)
        self.assertEqual(interval.upper_g_per_kwh, 150.0)

        result = robust_break_even_lower_bound(
            shifted_energy_kwh=(1.0,),
            source_carbon=(interval,),
            destination_carbon=(CarbonInterval(0.0, 0.0),),
        )

        self.assertEqual(result.work_savings_lower_bound_g, 0.0)
        self.assertFalse(result.should_pause)


if __name__ == "__main__":
    unittest.main()
