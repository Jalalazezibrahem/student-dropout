# Quick Reference - Feature Logic & Interpretation

## Feature Relationships with Dropout Risk

### Engagement Features (NEGATIVE = PROTECTIVE)

#### total_clicks
- **What it means**: Total platform clicks by the student
- **Range**: 0 to 3000+
- **Impact on dropout**: 🟢 NEGATIVE correlation (more clicks = less dropout)
- **Interpretation**: 
  - High clicks (>1000) = Strong engagement signal ✓
  - Low clicks (<50) = Engagement concern ⚠️
- **Action**: Encourage platform interaction

#### number_of_activities  
- **What it means**: Count of completed activities
- **Range**: 0 to 100+
- **Impact on dropout**: 🟢 NEGATIVE correlation (more activities = less dropout)
- **Interpretation**:
  - High participation (>20) = Active involvement ✓
  - No participation (0) = Red flag ⚠️
- **Action**: Prompt to start activities

#### unique_materials
- **What it means**: Number of different course materials accessed
- **Range**: 0 to 100+
- **Impact on dropout**: 🟢 NEGATIVE correlation (broader = less dropout)
- **Interpretation**:
  - Broad coverage (>15) = Exploring course ✓
  - Narrow access (<5) = Limited engagement ⚠️
- **Action**: Recommend diverse materials

---

### Inactivity Feature (POSITIVE = HIGH RISK)

#### days_since_last
- **What it means**: Days since last recorded activity
- **Range**: 0 to 365+
- **Impact on dropout**: 🔴 POSITIVE correlation (more days = higher dropout)
- **Interpretation**:
  - Recent activity (<7 days) = Actively engaged ✓
  - Recent activity (7-14 days) = Normal ⚠️
  - Long gap (14-30 days) = Concerning ⚠️⚠️
  - Very long gap (>30 days) = Critical risk 🔴
- **Action**: Send re-engagement reminder immediately

---

### Performance Features (NEGATIVE = PROTECTIVE)

#### avg_score
- **What it means**: Average assessment score
- **Range**: 0-100
- **Impact on dropout**: 🟢 NEGATIVE correlation (higher score = less dropout)
- **Interpretation**:
  - Strong (>75) = Academic success ✓
  - Good (60-75) = On track ✓
  - Moderate (50-60) = Needs support ⚠️
  - Poor (<50) = At risk ⚠️⚠️
- **Action**: Offer tutoring or revision materials

#### num_assessments
- **What it means**: Total assessments taken
- **Range**: 0 to 50+
- **Impact on dropout**: 🟢 NEGATIVE correlation (more assessments = less dropout)
- **Interpretation**:
  - Active participation (>5) = Committed ✓
  - Some participation (1-5) = Showing effort ✓
  - Minimal participation (0) = Very concerning 🔴
- **Action**: Encourage assessment completion

---

## Combined Scenarios

### Scenario A: Positive Profile (LOW DROPOUT RISK)
```
total_clicks: 1200
number_of_activities: 40
unique_materials: 30
days_since_last: 2
avg_score: 80
num_assessments: 8

Profile: Active, recent, successful, committed
Prediction: LOW RISK ✓
```

### Scenario B: Negative Profile (HIGH DROPOUT RISK)
```
total_clicks: 20
number_of_activities: 2
unique_materials: 1
days_since_last: 50
avg_score: 25
num_assessments: 0

Profile: Inactive, dormant, struggling, uncommitted
Prediction: HIGH RISK 🔴
```

### Scenario C: Mixed Profile (MODERATE RISK)
```
total_clicks: 500
number_of_activities: 15
unique_materials: 10
days_since_last: 20
avg_score: 65
num_assessments: 3

Profile: Was engaged but losing momentum
Prediction: MODERATE RISK ⚠️
Action: Send support message soon
```

### Scenario D: Inactivity Overrides (HIGH DROPOUT RISK)
```
total_clicks: 800
number_of_activities: 30
unique_materials: 20
days_since_last: 60
avg_score: 75
num_assessments: 6

Profile: Was very engaged but completely inactive for 2 months
Prediction: HIGH RISK 🔴
Action: URGENT - Contact student immediately
Insight: Long inactivity is the strongest dropout predictor!
```

---

## Decision Rules (Simplified Tree Logic)

```
Is days_since_last > 30?
  YES → LIKELY HIGH RISK (unless other factors override)
  NO → Continue...

Is total_clicks < 50?
  YES → LIKELY HIGH RISK
  NO → Continue...

Is num_assessments == 0?
  YES → LIKELY HIGH RISK
  NO → Continue...

Is avg_score < 50?
  YES → LIKELY HIGH RISK
  NO → Continue...

Otherwise → LIKELY LOW RISK ✓
```

---

## Intervention Strategies by Risk Level

### 🟢 LOW RISK Students
- Encourage continued progress
- Recommend advanced materials
- Celebrate milestones
- No urgent action needed

### 🟡 MODERATE RISK Students  
- Send supportive message
- Suggest revision materials
- Encourage next milestone
- Check in weekly

### 🔴 HIGH RISK Students
- **URGENT**: Contact via multiple channels
- Offer mentor/instructor support
- Provide easier/foundational materials
- Set up weekly check-ins
- Consider prerequisite courses
- Send automated reminders

---

## What NOT to Do

❌ Ignore `days_since_last` - it's the strongest predictor!  
❌ Focus only on assessments - engagement matters more  
❌ Use accuracy alone - F1-score is better for imbalance  
❌ Assume linear relationships - trees learn non-linearity  
❌ Ignore class balance - weighted models needed  

---

## Key Takeaways

✅ **Engagement is protective** - More activity = less dropout  
✅ **Inactivity is alarming** - Long gaps predict withdrawal  
✅ **Commitment matters** - Assessment participation shows intent  
✅ **Performance helps** - Strong scores correlate with retention  
✅ **Interaction effects matter** - Active + recent + successful = safest  

---

## Model Confidence Levels

When probability is available:

| Probability Range | Risk Level | Confidence | Action |
|------------------|-----------|-----------|--------|
| 0-20% | Very Low | Very High | Monitor only |
| 20-40% | Low | High | Standard support |
| 40-60% | Uncertain | Medium | Increased monitoring |
| 60-80% | High | High | Active intervention |
| 80-100% | Very High | Very High | Urgent action |

---

## Glossary

- **Dropout/Withdrawn**: Student formally withdrew or stopped attending
- **At-risk**: Student with high probability of withdrawal
- **Engagement**: Measurable interaction with course materials and activities
- **Inactivity**: Period without any recorded platform activity
- **F1-score**: Harmonic mean of precision and recall (0-1, higher is better)
- **Class imbalance**: Unequal distribution of dropout vs. non-dropout students
- **Feature importance**: How much each feature contributes to predictions
- **Pipeline**: Automated sequence of data processing and modeling steps

---

## Example Dashboard Walkthrough

1. **Input student profile**:
   - Enter values for 6 features
   - Tooltips explain each metric

2. **Click "Predict Risk"**:
   - Model processes the input
   - Results display on Risk Assessment tab

3. **Review prediction**:
   - See if student is HIGH or LOW risk
   - Check dropout probability percentage
   - View input features snapshot

4. **Check indicators**:
   - Go to Feature Importance Analysis tab
   - See ✓ positive signals (good signs)
   - See ⚠️ risk signals (concern areas)

5. **Get recommendations**:
   - View Recommendations tab
   - Personalized actions based on risk level
   - Specific suggestions based on feature values

6. **Keep records**:
   - Visit Complete Student Profile tab
   - Print/save the summary
   - Track interventions over time

---

## For Educators & Advisors

### Weekly Check-In Template

**Student Name**: ________________  
**Risk Level**: HIGH / MODERATE / LOW  

**Engagement Metrics**:
- Last activity: _____ days ago
- Course materials accessed: _____
- Assessments completed: _____

**Performance**:
- Average score: _____
- Trend: Improving / Stable / Declining

**Intervention Notes**:
- Action taken: _________________
- Follow-up date: _________________
- Support provided: _________________

---

**Remember**: The model is a tool for identifying at-risk students early. Human judgment and compassion are essential for effective interventions.
