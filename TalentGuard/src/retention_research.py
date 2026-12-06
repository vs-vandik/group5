"""Employee profile descriptions and possible retention measures for the demo."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EmployeeProfile:
    name: str
    description: str
    training_employees: int
    training_leavers: int
    characteristics: tuple[str, ...]
    measures: tuple[str, ...]


TRAINING_SAMPLE_SIZE = 1029

PROFILES = {
    0: EmployeeProfile(
        "Dissatisfied employees",
        "Employees in this group tend to be dissatisfied with the job itself. "
        "Their ratings of the work environment and work–life balance are closer to average.",
        284, 60,
        (
            "Lowest average job satisfaction (1.43 out of 4).",
            "About five years at the company and typically an early job level.",
            "Highest overtime share (32%) and highest observed attrition in the training sample.",
        ),
        (
            "Use short, regular stay interviews and anonymous surveys to understand what makes the job less satisfying.",
            "Look for patterns by team and coach managers on building stronger working relationships.",
            "Offer job crafting workshops so employees can reshape tasks and take on meaningful challenges. Follow up afterwards.",
            "Discuss development, promotion prospects, recognition, bonuses or benefits.",
            "Agree on one concrete next step after each conversation and use short pulse surveys to track changes.",
        ),
    ),
    1: EmployeeProfile(
        "Satisfied but loosely tied",
        "Employees in this group generally like their jobs but may feel less tied to the company. "
        "A new manager or an outside offer may prompt them to reconsider staying.",
        426, 61,
        (
            "Largest training-sample group and highest average job satisfaction (3.51 out of 4).",
            "About five years at the company and typically an early job level.",
            "Fewest training sessions (about two in the prior year).",
        ),
        (
            "Pair employees with experienced mentors and offer longer-term projects that build relationships.",
            "Make career paths and training opportunities visible. Consider benefits that grow with tenure.",
            "Offer ways to build local ties, such as volunteering, team activities or relocation support.",
            "Check in promptly around changes such as a new manager or an outside offer. Start with proportionate, low-cost measures.",
        ),
    ),
    2: EmployeeProfile(
        "Experienced seniors on a plateau",
        "Employees in this group typically hold senior roles and have been in the company for many years. "
        "Limited opportunities for new challenges may affect engagement even when employees stay.",
        154, 19,
        (
            "About 16 years at the company and eight years since the last promotion.",
            "Highest average job level, roughly twice the income of the other groups, and the largest share of managers (26%).",
            "Average job satisfaction of 2.69 out of 4 and lowest observed attrition in the training sample.",
        ),
        (
            "Ask how employees see their career prospects and whether their work offers enough challenge.",
            "Offer job rotation, job crafting, new projects or cross-functional responsibilities.",
            "Recognize expertise through specialist roles, visibility on strategic work or flexible arrangements.",
            "Coach managers to hold regular career conversations and recognize employees’ contributions.",
            "Make mentoring a recognized responsibility and support succession planning and knowledge transfer. Track engagement as well as departures.",
        ),
    ),
    3: EmployeeProfile(
        "Highly trained employees",
        "Employees in this group participate in training frequently. "
        "Opportunities to apply new skills and concerns about the work environment are worth exploring.",
        165, 26,
        (
            "Highest training participation (about five sessions in the prior year).",
            "Lowest average work-environment satisfaction (2.50 out of 4) and lowest overtime share (24%).",
            "About six years at the company and typically an early job level.",
        ),
        (
            "Keep investing in training and offer projects where employees can apply new skills.",
            "Discuss a career plan after training and prioritize development connected to day-to-day work.",
            "Support recently promoted employees with mentoring, a buddy system or flexible arrangements.",
            "Reserve consideration of retention agreements for costly individual programs.",
            "Use stay interviews or surveys to understand concerns about the work environment.",
        ),
    ),
}

OVERTIME_MEASURES = (
    "Review overtime by team regularly and identify patterns of repeated overtime.",
    "Check whether staffing, planning or peak workloads are driving overtime and adjust work allocation where possible.",
    "Discuss clear limits and suitable compensation or time off. Protect recovery time and set expectations for after-hours contact.",
    "Make workload a regular topic in check-ins and stay interviews.",
)
OVERTIME_PRIORITY = (
    "Prioritize a conversation about workload and job satisfaction when overtime occurs alongside the low job satisfaction "
    "that characterizes this profile."
)
