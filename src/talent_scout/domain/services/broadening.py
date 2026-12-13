from dataclasses import dataclass

from talent_scout.domain.models import LocationScope, SearchPlan


@dataclass(frozen=True, slots=True)
class BroadeningStep:
    plan: SearchPlan
    description: str
    location_broadened: bool


@dataclass(frozen=True, slots=True)
class SearchBroadener:
    max_days_old_cap: int = 90
    radius_km: int = 50

    def broaden(self, plan: SearchPlan, retry_number: int) -> BroadeningStep:
        if plan.location and retry_number <= 1:
            return self._widen_window_and_radius(plan)
        if plan.location:
            return self._go_nationwide(plan)
        return self._widen_nationwide_window(plan)

    def _widen_window_and_radius(self, plan: SearchPlan) -> BroadeningStep:
        days = min(plan.max_days_old * 2, self.max_days_old_cap)
        updated = plan.model_copy(
            update={"max_days_old": days, "title_only": False, "distance_km": self.radius_km}
        )
        return BroadeningStep(
            plan=updated,
            description=(
                f"Widened the date window to {days} days, searched full posting text instead of "
                f"titles only, and extended the radius to {self.radius_km} km around "
                f"{plan.location}."
            ),
            location_broadened=True,
        )

    def _go_nationwide(self, plan: SearchPlan) -> BroadeningStep:
        updated = plan.model_copy(
            update={
                "location": None,
                "location_scope": LocationScope.COUNTRY,
                "distance_km": None,
                "max_days_old": self.max_days_old_cap,
                "title_only": False,
            }
        )
        return BroadeningStep(
            plan=updated,
            description=(
                f"Dropped the location filter ({plan.location}) to search all of "
                f"{plan.country_code.upper()} over the last {self.max_days_old_cap} days."
            ),
            location_broadened=True,
        )

    def _widen_nationwide_window(self, plan: SearchPlan) -> BroadeningStep:
        days = (
            self.max_days_old_cap
            if not plan.title_only
            else min(plan.max_days_old * 2, self.max_days_old_cap)
        )
        updated = plan.model_copy(update={"max_days_old": days, "title_only": False})
        return BroadeningStep(
            plan=updated,
            description=(
                f"Widened the date window to {days} days and searched full posting text across "
                f"all of {plan.country_code.upper()}."
            ),
            location_broadened=False,
        )
