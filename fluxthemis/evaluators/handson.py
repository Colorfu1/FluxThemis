"""HandsOn leaderboard metrics for the selected trial plan."""

from fluxthemis.engines.utils import EVALUATORS

from .success_rate import SuccessRateEvaluator


@EVALUATORS.register_module()
class HandsOnSuccessRateEvaluator(SuccessRateEvaluator):
    """Score native trial outcomes with handson-eval-v1 task weighting."""

    def on_run_plan(self, tasks, episodes_per_task):
        """Use the configured quotas for smoke, development and full runs."""
        from handson.evaluation import leaderboard

        super().on_run_plan(tasks, episodes_per_task)
        self.quotas = dict(episodes_per_task)
        self.suites = {
            row['task']: row['suite']
            for row in leaderboard.manifest('multi_task')
        }

    def summarize(self):
        """Include every planned slot in the official task and suite rates."""
        from handson.evaluation import leaderboard

        metrics = super().summarize()
        completed = {(r.task_id, r.episode_index): r for r in self.results}
        rows = []
        for task_id, quota in self.quotas.items():
            for index in range(quota):
                result = completed.get((task_id, index))
                rows.append(
                    dict(
                        task=task_id,
                        suite=self.suites[task_id],
                        status=(result.info.get('native_trial_status',
                                                'scored')
                                if result else 'missing'),
                        success=result.success if result else None))
        scores = leaderboard.score(rows, 'multi_task')
        metrics['handson'] = dict(
            overall=scores['overall'], suites=scores['suites'])
        metrics['overall']['success_rate'] = scores['overall']['rate']
        for task in scores['tasks']:
            task_id = task['task']
            if task_id not in metrics['tasks']:
                metrics['tasks'][task_id] = self._aggregate([])
            metrics['tasks'][task_id]['success_rate'] = task['rate']
        return metrics
