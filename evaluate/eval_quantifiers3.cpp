//
// Created by peter on 2027-01-01.
//


#include "eval_quantifiers_factory.h"
#include "eval_records.h"
#include "eval_formulaclass.h"

template <bool HasCriterion>
const valms* eval_anyn_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    const valms* res;
    int found = 0;
    std::vector<const valms*> tot {};
    while (!qm.ended() && found < qm.computedcntforquota)
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        tot.push_back(emf.evalinternal(*fc.fcright, context,threadnumber));
        found++;
        qm.multipleadvance();
    }
    if (found == 0)
    {
        return &FALSE_VALMS;
    }
    valms& newres = emf.alloc_valms(threadnumber,res->t);
    idealizeset(tot,newres);
    return &newres;
}

template <bool HasCriterion>
const valms* eval_existsn_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    const valms* res;
    int found = 0;
    while (!qm.ended() && found < qm.computedcntforquota)
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        found += to_mtbool(*emf.evalinternal(*fc.fcright, context,threadnumber)).v.bv ? 1 : 0;
        qm.multipleadvance();
    }
    return found >= qm.computedcntforquota ? &TRUE_VALMS : &FALSE_VALMS;
}

template <bool HasCriterion>
const valms* eval_foralln_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    const valms* res;
    auto found = static_cast<long long int>(qm.computedcntforquota);
    while (!qm.ended() && found >= 0)
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        found -= to_mtbool(*emf.evalinternal(*fc.fcright, context,threadnumber)).v.bv ? 0 : 1;
        qm.multipleadvance();
    }
    return found <= 0 ? &TRUE_VALMS : &FALSE_VALMS;
}

template <bool HasCriterion>
const valms* eval_existsnunique_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    LONGINT found = 0;
    while (!qm.ended() && found < qm.computedcntforquota)
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        if (to_mtbool(*emf.evalinternal(*fc.fcright, context,threadnumber)).v.bv)
            found++;
        qm.multipleadvance();
    }
    bool b = found == qm.computedcntforquota;
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            auto c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        if (to_mtbool(*emf.evalinternal(*fc.fcright, context,threadnumber)).v.bv)
            return &FALSE_VALMS;

        qm.multipleadvance();
    }
    return b ? &TRUE_VALMS : &FALSE_VALMS;
}



namespace {

    const bool reg_quantifiers1 =
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqany, StorageMode::CPU, FilterMode::None},
            &eval_anyn_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqany, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_anyn_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqanyn, StorageMode::CPU, FilterMode::None},
            &eval_anyn_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqanyn, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_anyn_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexistsn, StorageMode::CPU, FilterMode::None},
            &eval_existsn_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexistsn, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_existsn_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexistsunique, StorageMode::CPU, FilterMode::None},
            &eval_existsnunique_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexistsunique, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_existsnunique_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexistsunique, StorageMode::CPU, FilterMode::None},
            &eval_existsnunique_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexistsunique, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_existsnunique_cpu<true>) &&


        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqforalln, StorageMode::CPU, FilterMode::None},
            &eval_foralln_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqforalln, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_foralln_cpu<true>);


} // namespace