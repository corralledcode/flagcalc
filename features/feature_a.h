//
// Created by peter on 2026-12-29.
//

#ifndef FLAGCALC_FEATURE_A_H
#define FLAGCALC_FEATURE_A_H
#include "feature.h"
#include <atomic>
#include <chrono>
#include <csignal>
#include <future>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>


class abstractcheckcriterionfeature : public feature
{
protected:

    PluginManager plugin_manager;
    std::vector<ams> measures {};
    mrecords rec {};
    // std::vector<crit*> crs {};
    // std::vector<crit*(*)(mrecords*)> crsfactory {};
    // std::vector<meas*> mss {};
    // std::vector<meas*(*)(mrecords*)> mssfactory {};
    // std::vector<tally*> tys {};
    // std::vector<tally*(*)(mrecords*)> tysfactory {};
    // std::vector<set*> sts {};
    // std::vector<set*(*)(mrecords*)> stsfactory {};
    // std::vector<set*> oss {};
    // std::vector<set*(*)(mrecords*)> ossfactory {};
    // std::vector<strmeas*> rms {};
    // std::vector<strmeas*(*)(mrecords*)> rmsfactory {};
    // std::vector<gmeas*> gms {};
    // std::vector<gmeas*(*)(mrecords*)> gmsfactory {};
    // std::vector<uncastmeas*> ucs {};
    // std::vector<uncastmeas*(*)(mrecords*)> ucsfactory {};

public:
    std::vector<std::pair<std::string,measuretype>> availablefunctions {};
    void setthread_count(const unsigned thread_countin) override {
        feature::setthread_count(thread_countin);
        rec.thread_count = thread_count;
        rec.boolrecs.thread_count = thread_count;
        rec.intrecs.thread_count = thread_count;
        rec.doublerecs.thread_count = thread_count;
        rec.setrecs.thread_count = thread_count;
        rec.tuplerecs.thread_count = thread_count;
        rec.uncastrecs.thread_count = thread_count;
        rec.stringrecs.thread_count = thread_count;
        rec.graphrecs.thread_count = thread_count;
        rec.uncastrecs.thread_count = thread_count;
    }

    virtual void listoptions() override {
        feature::listoptions();
    }
    abstractcheckcriterionfeature( std::istream* is, std::ostream* os, workspace* ws ) : feature( is, os, ws) {

        std::string path = globalcfg->configMap.dirs.plugins_dir;
        if (path.empty())
            path = (std::filesystem::path(PLUGINSFOLDER) / std::string(PLUGINSSUBFOLDER)).string();

        plugin_manager.loadPluginsFromDir(path);
        for (auto path : globalcfg->configMap.plugin_paths)
        {
            fs::path p(path);
            if (p.empty())
                continue;
            std::error_code ec;
            if (!fs::exists(p, ec)) {
                std::cerr << "Path " << p << " from plugin_files (json) does not exist on disk.\n";
                return;
            }

            if (fs::is_directory(p, ec)) {
                plugin_manager.loadPluginsFromDir(p);
            } else if (fs::is_regular_file(p, ec)) {
                plugin_manager.loadPluginsFromFile(p);
            } else {
                std::cerr << "plugin_files path " << p << " (from json) exists, but is another type (e.g., symlink, socket).\n";
            }
        }

        // 3. List available registered function names (e.g., to populate a UI menu)
        // for (const std::string& name : plugin_manager.allAvailableFunctions()) {
            // std::cout << "Loaded function: " << name << "\n";
        // }
        register_plugin(plugin_manager.factories);
        availablefunctions = plugin_manager.allAvailableFunctions();

    }

    ~abstractcheckcriterionfeature() {

        /*
        for (VERTEX_t i = 0; i < crs.size();++i) {
            delete crs[i];
        }
        for (VERTEX_t i = 0; i < mss.size(); ++i) {
            delete mss[i];
        }
        for (VERTEX_t i = 0; i < tys.size(); ++i) {
            delete tys[i];
        }
        for (VERTEX_t i = 0; i < sts.size(); ++i) {
            delete sts[i];
        }
        for (VERTEX_t i = 0; i < oss.size(); ++i) {
            delete oss[i];
        }
        for (VERTEX_t i = 0; i < rms.size(); ++i) {
            delete rms[i];
        }
        for (VERTEX_t i = 0; i < gms.size(); ++i) {
            delete gms[i];
        }
        for (VERTEX_t i = 0; i < ucs.size(); ++i) {
            delete ucs[i];
        }*/
    }


};

// inline void readfromfileandremovecomments(std::string ifpath, std::string ifname, std::vector<std::string>& out, std::vector<std::string>& pyinclude );

// two Internet-sourced functions:
inline std::string removeComments(const std::string& inputFilePath) {
    std::ifstream inFile(inputFilePath, std::ios::binary);
    if (!inFile.is_open()) {
        std::cerr << "Error opening file: " << inputFilePath << std::endl;
        return "";
    }

    std::ostringstream resultStream;
    char current, next;
    bool inString = false;
    bool inSingleComment = false;
    bool inMultiComment = false;

    while (inFile.get(current)) {
        if (inSingleComment) {
            if (current == '\n' || current == '\r') {
                inSingleComment = false;
                resultStream.put(current);
            }
            continue;
        }

        if (inMultiComment) {
            if (current == '*' && inFile.peek() == '/') {
                inFile.get(next);
                inMultiComment = false;
            }
            continue;
        }

        if (inString) {
            if (current == '\\') {
                resultStream.put(current);
                if (inFile.get(next)) resultStream.put(next);
                continue;
            }
            if (current == '"') {
                inString = false;
            }
            resultStream.put(current);
            continue;
        }

        if (current == '"') {
            inString = true;
            resultStream.put(current);
        } else if (current == '/' && inFile.peek() == '/') {
            inFile.get(next);
            inSingleComment = true;
        } else if (current == '/' && inFile.peek() == '*') {
            inFile.get(next);
            inMultiComment = true;
        } else {
            resultStream.put(current);
        }
    }

    inFile.close();
    return resultStream.str();
}

inline std::vector<std::string> splitIntoLines(const std::string& str) {
    std::vector<std::string> lines;
    std::stringstream ss(str);
    std::string line;
    while (std::getline(ss, line)) {
        lines.push_back(line);
    }
    return lines;
}

inline void readfromfile( std::string ifpath, std::string ifname, std::vector<std::string>& out, std::vector<std::string>& pyinclude )
{
    out.clear();
    ifname = ensure_path(ifname,ifpath).string();
    // std::cout << "Opening file " << ifname << "\n";
    // auto lines = splitIntoLines(removeComments(ifname));
    auto line = removeComments(ifname);
    std::istringstream linestream(line);
    std::string token;

    // Extract whitespace-delimited chunks

    std::string dat = "";
    std::string tmp {};
    while (linestream >> tmp) {
        bool changed = false;
        if (tmp == "#include") {
            linestream >> tmp;
            if (tmp.size() >= 2 && ((tmp[0] == '\"' && tmp[tmp.size()-1] == '\"') || (tmp[0] == '<' && tmp[tmp.size()-1] == '>'))) {
                tmp = tmp.substr(1, tmp.size()-2);
            }
            std::vector<std::string> includedout {};
            readfromfile(ifpath, tmp, includedout, pyinclude);
            for (auto s : includedout) {
                out.push_back(s);
            }
            continue;
        }
        if (tmp == "#pyinclude") {
            linestream >> tmp;
            if (tmp.size() >= 2 && ((tmp[0] == '\"' && tmp[tmp.size()-1] == '\"') || (tmp[0] == '<' && tmp[tmp.size()-1] == '>'))) {
                tmp = tmp.substr(1, tmp.size()-2);
            }
            pyinclude.push_back(tmp);
            continue;
        }

        if (tmp != "END" && tmp != "###")
        {
            dat += " " + tmp + " ";
            changed = true;
            while (linestream >> tmp && tmp != "END" && tmp != "###")
                dat += " " + tmp + " ";
        }
        if (changed)
            out.push_back(dat);
        dat = "";
    }
}



struct compactcmdline
{
    std::string t;
    int i;
    bool n;
};

inline compactcmdline parsecompactcmdline( std::string& s )
{
    compactcmdline res;
    res.t = "";
    int j = 0;
    if (!s.empty() && s[0] == 'n')
    {
        res.n = true;
        j = 1;
    } else
    {
        res.n = false;
        j = 0;
    }
    while (s.size() > j && isalpha(s[j]))
        res.t.push_back(s[j++]);
    if (j >= s.size())
    {
        res.i = 0;
        return res;
    }
    if (is_number(s.substr(j,s.size()-j)))
        res.i = std::stoi( s.substr(j,s.size()-j));
    else
        res.i = 0;
    return res;

}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///  Poll Futures and Display Progress...
///









namespace {
    std::atomic<std::atomic<bool>*> g_cancel_ptr{nullptr};

    void sigint_cancel_handler(int) noexcept {
        if (auto* flag = g_cancel_ptr.load(std::memory_order_relaxed)) {
            flag->store(true, std::memory_order_relaxed);
        }
    }
} // namespace


template<typename T, typename LaunchFn>
bool runthreads_impl(thrrecords<T>& r, size_t total_work, LaunchFn&& launch_worker) {
    r.reset_progress();
    g_cancel_ptr.store(&r.cancel_requested, std::memory_order_relaxed);
    auto prev_handler = std::signal(SIGINT, sigint_cancel_handler);

    const int num_threads = std::max(1, static_cast<int>(r.thread_count));
    const double section = static_cast<double>(r.sz) / static_cast<double>(num_threads);
    std::vector<std::future<void>> t(num_threads);

    // 1. Launch workers
    for (int m = 0; m < num_threads; ++m) {
        const auto startidx = static_cast<WORKSPACEINDEX_t>(m * section);
        const auto stopidx  = (m == num_threads - 1)
                            ? static_cast<WORKSPACEINDEX_t>(r.sz)
                            : static_cast<WORKSPACEINDEX_t>((m + 1.0) * section);
        t[m] = std::async(std::launch::async, [&, startidx, stopidx]() {
            launch_worker(startidx, stopidx);
        });
    }

    // 2. ---> ZERO-LATENCY POLLING BLOCK <---



    // using namespace std::chrono;
    // const auto start_time = steady_clock::now();
    // auto last_print = start_time;
    // bool printed_bar = false;

    // for (int m = 0; m < num_threads; ++m) {
        // while (t[m].wait_for(50ms) != std::future_status::ready) {
            // const auto now = steady_clock::now();
            // if (now - start_time >= 200ms && now - last_print >= 250ms) {
                // const size_t done = r.completed.load(std::memory_order_relaxed);
                // const double pct  = (total_work > 0) ? (100.0 * done / total_work) : 100.0;
                // std::cout << "\rProgress: " << std::fixed << std::setprecision(1)
                          // << pct << "% (" << done << " / " << total_work << ") [Ctrl+C to stop]"
                          // << std::flush;
                // last_print = now;
                // printed_bar = true;
            // }
        // }
        // t[m].get();
    // }




    using namespace std::chrono;
    const auto start_time = steady_clock::now();
    bool printed_bar = false;

    for (int m = 0; m < num_threads; ++m) {
        while (t[m].wait_for(50ms) != std::future_status::ready) {
            if (steady_clock::now() - start_time >= 200ms) {
                const size_t done = r.completed.load(std::memory_order_relaxed);
                const double pct  = (total_work > 0) ? (100.0 * done / total_work) : 100.0;
                std::cout << "\rProgress: " << std::fixed << std::setprecision(1)
                          << pct << "% (" << done << " / " << total_work << ") [Ctrl+C to stop]"
                          << std::flush;
                printed_bar = true;
            }
        }
        t[m].get(); // Propagate exceptions and collect worker `m` immediately
    }

    std::signal(SIGINT, prev_handler);
    g_cancel_ptr.store(nullptr, std::memory_order_relaxed);

    if (printed_bar) {
        if (r.is_cancelled()) {
            std::cout << "\nTerminated early at " << r.completed.load() << " / " << total_work << ".\n";
        } else {
            std::cout << "\rProgress: 100.0% (" << total_work << " / " << total_work << ") - Done!\n";
        }
    }

    return !r.is_cancelled();
}














template<typename T>
bool runthreads(const int iidx, const params& ps, thrrecords<T>& r) {
    return runthreads_impl(r, r.sz, [&](WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx) {
        r.threadfetch(startidx, stopidx, iidx, ps);
    });
}

template<typename T>
bool runthreadspartial(const int iidx, const params& ps, thrrecords<T>& r,
                       std::vector<BOOL_t>* todo)
{
    const size_t total_todo = todo
        ? static_cast<size_t>(std::count(todo->begin(), todo->end(), true))
        : static_cast<size_t>(r.sz);

    return runthreads_impl(r, total_todo, [&](WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx) {
        r.threadfetchpartial(startidx, stopidx, iidx, ps, todo);
    });
}

/// end of progress and runthreads and terminate option code
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


template<typename T>
class threaddata
{
public:
  std::vector<T> d {};
};


template<typename T>
void populatewi(workspace* _ws, chkmeasaitem<T>* wi, std::vector<T>& threaddata, std::vector<WORKSPACEINDEX_t> items, std::vector<WORKSPACEINDEX_t>& eqclass,
    std::vector<graphtype*>& glist, std::vector<neighborstype*>& nslist,
    std::vector<BOOL_t>& todo ) {

    wi->res.resize(eqclass.size());
    wi->meas.resize(eqclass.size());
    wi->parentbool.resize(eqclass.size());
    wi->parentboolcnt = 0;
    wi->fpslist = {};
    wi->glist.resize(eqclass.size());
    wi->sorted.resize(eqclass.size());
    wi->gnames.resize(eqclass.size());
    wi->nslist.resize(eqclass.size());

    for (WORKSPACEINDEX_t m=0; m < eqclass.size(); ++m)
    {
        wi->parentbool[m] = todo[m];
        wi->parentboolcnt += (todo[m] ? 1 : 0);
        if (todo[m])
        {
            if constexpr (std::is_same_v<T, SETITR_ptr>) {
                wi->res[m]  = threaddata[m] ? threaddata[m] : nullptr;
                wi->meas[m] = threaddata[m] ? threaddata[m] : nullptr;
            } else
            {
                wi->res[m]  = threaddata[m];
                wi->meas[m] = threaddata[m];
            }
            wi->glist[m] = glist[m];
            wi->sorted[m] = m;
            wi->nslist[m] = nslist[m];
        }
    }

    wi->name = _ws->getuniquename(wi->classname);
    _ws->items.push_back(wi);
}


struct storedprocstruct
{
    std::string name;
    ams a;
    namedparams nps;
    std::string body;
    int iidx;
};

#ifdef FLAGCALCWITHPYTHON
struct pythonmethodstruct {
    std::string name;
    py::object m;
    namedparams nps;
    namedparams ips; // e.g. dim, adjmatrix, etc.
    ams a;
    int iidx;
    std::string filename;
};

#endif


class checkcriterionfeature : public abstractcheckcriterionfeature {
protected:

    std::vector<itn*> iter {};
    std::vector<int> litnumps {};
    std::vector<measuretype> littypes {};
    std::vector<std::string> litnames {};
    std::vector<storedprocstruct> storedprocedures {};

#ifdef FLAGCALCWITHPYTHON
    std::vector<pythonmethodstruct> pythonmethods {};
    bool is_pyinterpreterstarted = false;
#endif

    itn* newiteration( measuretype mtin, int roundin, const ams& ain, const bool hiddenin = false )
    {
        int j = -1;
        auto resi = new itn;
        auto p = rec.pmsvMap.at(mtin);
        j = p->size();
        p->emplace_back(ain.a);

        resi->nps = ain.a->nps;
        resi->t = mtin;
        resi->round = roundin;
        resi->iidx = rec.maxm()+1;
        rec.addm(resi->iidx,resi->t,j);
        rec.thread_count = thread_count;
        resi->hidden = hiddenin;
        //resi->ps.clear();
        return resi;

    }

    int lookupstoredprocedure( const std::string sin, const int roundin )
    {
        for (size_t i = 0; i < storedprocedures.size(); ++i)
        {
            auto& sps = storedprocedures[i];
            if (sin == sps.name) {
                if (sps.iidx < 0)
                {
                    ams a = sps.a;
                    namedparams nps = sps.nps;
                    std::string s = bindformula(sps.body, sps.a.t, roundin );

                    std::unique_ptr<AbstractMeas> new_meas;
                    switch (a.t)
                    {
                    case mtbool:
                        {
                            auto p = std::make_unique<sentofcrit>(&rec,litnumps,littypes,litnames, nps , s, sps.name);
                            p->negated = false;
                            new_meas = std::move(p);
                            break;
                        }
                    case mtdiscrete:
                        {
                            auto p = std::make_unique<formtally>(&rec,litnumps,littypes,litnames, nps, s, sps.name);
                            new_meas = std::move(p);
                            break;
                        }
                    case mtcontinuous:
                        {
                            auto p = std::make_unique<formmeas>(&rec,litnumps,littypes,litnames, nps,s, sps.name);
                            new_meas = std::move(p);
                            // mss.push_back(a.a);
                            break;
                        }
                    case mtset:
                        {
                            auto p = std::make_unique<formset>(&rec,litnumps,littypes,litnames, nps, s, sps.name);
                            new_meas = std::move(p);
                            // sts.push_back(a.a.ss);
                            break;
                        }
                    case mttuple:
                        {
                            auto p = std::make_unique<formtuple>(&rec,litnumps,littypes,litnames,nps, s, sps.name);
                            new_meas = std::move(p);
                            // oss.push_back(a.a.os);
                            break;
                        }
                    case mtstring:
                        {
                            auto p = std::make_unique<formstring>(&rec,litnumps,littypes,litnames,nps, s, sps.name);
                            new_meas = std::move(p);
                            // rms.push_back(a.a.rs);
                            break;
                        }
                    case mtgraph:
                        {
                            auto p = std::make_unique<formgraph>(&rec,litnumps,littypes,litnames,nps, s, sps.name);
                            new_meas = std::move(p);
                            // gms.push_back(a.a.gs);
                            break;
                        }
                    default:
                        std::cerr << "No support here for mtuncast\n";
                        return -1;
                    }
                    a.a = new_meas.release();
                    measures.push_back(a);

                    auto it = newiteration(a.t,roundin,a,true);

                    // int j = addmeas( sps.name, sps.a.t, roundin);
                    it->nps = std::move(nps);
                    iter.push_back(it);

                    int j = iter.size()-1;
                    litnumps.push_back(it->nps.size());
                    littypes.push_back(a.t);
                    litnames.push_back(sps.name);
                    sps.iidx = j;
                    storedprocedures[i] = sps;
                    return sps.iidx;
                } else
                    return sps.iidx;
            }
        }
        return -1;
    }

#ifdef FLAGCALCWITHPYTHON

    int lookuppythonmethod( const std::string sin, const int roundin )
    {
        for (auto i = 0; i < pythonmethods.size(); ++i)
        {
            auto pym = pythonmethods[i];
            if (sin == pym.name) {
                if (pym.iidx < 0)
                {
                    ams a = pym.a;
                    namedparams nps = pym.nps;

                    std::string s {};

                    a.a = std::make_unique<pythonuncastmeas>(&rec,pym.m,pym.nps,pym.ips,pym.name).release();

                    auto it = newiteration(a.t,roundin,a,true);


                    it->nps = nps;
                    iter.push_back(it);

                    int j = iter.size()-1;
                    litnumps.push_back(nps.size());
                    littypes.push_back(a.t);
                    litnames.push_back(pym.name);
                    pym.iidx = j;
                    pythonmethods[i] = pym;
                    return pym.iidx;
                } else
                    return pym.iidx;
            }
        }
        return -1;
    }

#endif

    void addstoredproc( const std::string sin )
    {

        std::vector<std::string> parsedstring = parsecomponents( sin );
        if (parsedstring.size() > 1)
        {
            ams a {};
            a.t = mtbool;
            bool found = false;
            for (auto tname : measuretypenames)
                if (parsedstring[0] == tname.second)
                {
                    a.t = tname.first;
                    found = true;
                }
            if (!found)
            {
                std::cout << "Unknown stored procedure type " << parsedstring[0]
                    << "; using " << measuretypenames[a.t] << std::endl;
            }

            std::string name = parsedstring[1];
            if (lookupiter(name) >= 0)
            {
                std::cout << "Stored procedure name already exists (" << name << ")" << std::endl;
                return;
            }

            storedprocstruct sps;

            int i = 2;
            if (parsedstring.size() >= 4 && parsedstring[i] == "(")
            {
                ++i;
                std::vector<std::string> psstring {};
                while (i < parsedstring.size() && parsedstring[i] != ")")
                    psstring.push_back(parsedstring[i++]);
                ++i;

                for (VERTEX_t j = 0; j < psstring.size(); j += 3)
                {
                    std::string ptype = psstring[j];
                    std::string pname = psstring[j+1];
                    valms v;
                    v.t = mtdiscrete;
                    bool found = false;
                    for (auto tname : measuretypenames)
                        if (ptype == tname.second)
                        {
                            v.t = tname.first;
                            found = true;
                        }
                    if (!found)
                    {
                        std::cout << "Unknown stored procedure variable type " << ptype
                            << "; using " << measuretypenames[v.t] << std::endl;
                    }
                    sps.nps.add_parameter(v.t,pname);
                }
            }

            std::string form {};
            for ( ; i < parsedstring.size(); ++i)
                form += parsedstring[i] + " ";

            // std::cout << name << ": " << form << std::endl;

            sps.name = name;
            sps.body = form;
            sps.a = a;
            sps.iidx = -1;
            storedprocedures.push_back(std::move(sps));

        } else
        {
            std::cout << "Empty stored procedure" << std::endl;
        }
    }


    int lookupiter( const std::string sin )
    {
        std::string sn;
        valms res;
        for (auto i = 0; i < iter.size(); ++i)
        {
            auto a = rec.lookup(iter[i]->iidx);
            sn = a.a->shortname;
/*
            switch (a.t)
            {
            case mtbool: sn = a.a.cs->shortname;
                break;
            case mtdiscrete: sn = a.a.ts->shortname;
                break;
            case mtcontinuous: sn = a.a.ms->shortname;
                break;
            case mtset: sn = a.a.ss->shortname;
                break;
            case mttuple: sn = a.a.os->shortname;
                break;
            case mtstring: sn = a.a.rs->shortname;
                break;
            case mtgraph: sn = a.a.gs->shortname;
                break;
            }*/
            if (sn == sin)
                return iter[i]->iidx;

        }
        return -1;

    }

    int addmeas(const std::string sin, const measuretype mtin, const int roundin )
    {
        int li = lookupiter(sin);
        if (li >= 0)
            return li;
        /*
        for (VERTEX_t i = 0; i < stsfactory.size(); ++i)
        {
            if (sin == sts[i]->shortname)
            {
                ams a;
                a.t = measuretype::mtset;
                a.a.ss = (*stsfactory[i])(&rec);
                iter.push_back(newiteration(mtset,roundin,a,true));  // hide also those of pssz == 0
                int j = iter.size()-1;

                litnumps.push_back(sts[i]->npssz);
                littypes.push_back(a.t);
                litnames.push_back(sin);
                return j;
            }
        }*/
        ams a;
        bool found = false;
        for (auto fpair : availablefunctions)
        {
            found = fpair.first == sin;
            if (found)
            {
                a.t = fpair.second;
                if (auto it = plugin_manager.factories.find(a.t); it != plugin_manager.factories.end() && it->second != nullptr) {
                    AbstractFactory<mrecords*>* factory = it->second;
                    a.a = factory->create(sin,&rec);
                } else {
                    std::cerr << "missing or empty dynamically-linked measure type \"" << sin << "\"\n";
                }
                break;
            }
        }
        if (found)
        {
            iter.push_back(newiteration(a.t,roundin,a,true));
            int j = iter.size()-1;

            litnumps.push_back(a.a->npssz);
            littypes.push_back(a.t);
            litnames.push_back(sin);
            return j;
        }
        return -1;
    }


    std::string bindformula( std::string sin, const measuretype mtin, const int roundin )
    {

        /* const std::regex r {"\\[([[:alpha:]]\\w*)\\]"};
        std::vector<std::string> out {}; */
        std::vector<std::string> out2 {};

        /* for (std::sregex_iterator p(sin.begin(),sin.end(),r); p!=std::sregex_iterator{}; ++p)
        {
            out.push_back((*p)[1]);
        } */
        const std::regex r2 {"([[:alpha:]]\\w*)"};
        for (std::sregex_iterator p( sin.begin(), sin.end(),r2); p != std::sregex_iterator{}; ++p)
        {
            out2.push_back((*p)[1]);
        }
        /*
        for (VERTEX_t i = 0; i < out.size(); ++i)
        {
            if (is_number(out[i]))
                continue;
            int idx = lookupiter(out[i]);
            if (idx < 0)
            {
                idx = lookupstoredprocedure(out[i], roundin);
                if (idx < 0)
                    idx = addmeas( out[i],mtin, roundin );
            }

            if (idx < 0)
                std::cout << "Unknown bracketed literal " << out[i] << std::endl;

            // std::string replacement = "[" + std::to_string(idx) + "]";
            std::string replacement = "[" + out[i] + "]";

            std::string pattern = "\\[" + out[i] + "\\]";
            std::regex reg(pattern);
            sin = std::regex_replace(sin,reg,replacement);
        }
        // std::cout << sin << "\n";
*/
        for (VERTEX_t i = 0; i < out2.size(); ++i)
        {
            if (is_operator(out2[i]))
                continue;

            if (is_number(out2[i]))
                continue;
            int idx = lookupiter(out2[i]);
            if (idx < 0)
            {
                idx = lookupstoredprocedure(out2[i], roundin);
                if (idx < 0)
                {
#ifdef FLAGCALCWITHPYTHON
                    idx = lookuppythonmethod(out2[i], roundin);
                    if (idx < 0) {
                        idx = addmeas( out2[i],mtin, roundin );
                    }
#else
                    idx = addmeas( out2[i],mtin, roundin );
#endif
                    // if (idx < 0)
                    // std::cout << " presumed variable " << out2[i] << std::endl;
                }
                // if (idx < 0)
                    // std::cout << " presumed variable " << out2[i] << std::endl;
            }

        }


        return sin;
    }



public:

    // std::vector<criterion*> cs {};
    // std::vector<measure*> ms {};
    // std::vector<std::pair<int,std::string>> mscombinations {};
    std::vector<std::string> sentences {};
    std::vector<std::string> formulae {};

    void clear()
    {
        rec.clear();
        iter.clear();
        litnumps.clear();
        littypes.clear();
        litnames.clear();
        storedprocedures.clear();
#ifdef FLAGCALCWITHPYTHON
        pythonmethods.clear();
#endif
        sentences.clear();
        formulae.clear();
    }


    std::string cmdlineoption() override { return "a"; }
    std::string cmdlineoptionlong() { return "checkcriteria"; }
    checkcriterionfeature( std::istream* is, std::ostream* os, workspace* ws ) : abstractcheckcriterionfeature( is, os, ws) {
        rec._ws = ws;
    }

    ~checkcriterionfeature() {
        // if (is_pyinterpreterstarted)
            // py::finalize_interpreter();
        // is_pyinterpreterstarted = false; // crashes when using multiple s's
    }
    void listoptions() override {
        abstractcheckcriterionfeature::listoptions();

        *_os << "\t" << "\"" << CMDLINE_ALL << "\": \t\t\t checks criteria for ALL graphs found on the workspace\n";
        *_os << "\t" << "\"" << CMDLINE_ENUMISOSSORTED << "\": \t\t checks criteria for each fingerprint-equivalent class\n";
        *_os << "\t" << "\t\t\t\t obtained by previous calls to \"-f\"\n";
        *_os << "\t" << "\"j=n\": uses n threads (set to 1 for any Python integration)\n";
        *_os << "\t" << "\"ipy=<filename>\": uses Python script ../python/<filename>.py\n";
        *_os << "\t" << "\"not=<n>\": \t\t applies the logical NOT to the criteria numbered n, prior to AND or OR\n";
        *_os << "\t" << "\"l=AND\": \t\t applies the logical AND to the criteria (\"m=\" is optional)\n";
        *_os << "\t" << "\"l=OR\": \t\t applies the logical OR to the criteria (\"m=\" is optional)\n";
        *_os << "\t" << "\"s=<sentence>\": applies the logical sentence inside the quotes to the criteria\n";
        *_os << "\t" << "\"is=<filename>\": applies the logical sentence in <filename> to the criteria\n";
        *_os << "\t" << "\"f=<graph>\": \t checks the criterion of <graph> embedding\n";
        *_os << "\t" << "\"nf=<graph>\": \t checks the criterion of NOT <graph> embedding\n";
        *_os << "\t" << "\"ft=<graph>\": \t counts the tally of <graph> embedding\n";
        *_os << "\t" << "\"if=<filename>\": applies the criteria of flag(s) in <filename> embedding\n";
        *_os << "\t" << "\"a=<expression>\": uses mathematical expression to serve as a measure\n";
        *_os << "\t" << "\"z=<expression>\": uses mathematical expression to serve as an integer\n";
        *_os << "\t" << "\"e=<expression>\": uses mathematical expression to serve as a set\n";
        *_os << "\t" << "\"p=<expression>\": uses mathematical expression to serve as a tuple\n";
        *_os << "\t" << "\"ia=<filename>\": uses the mathematical expression(s) in <filename> embedding\n";
        *_os << "\t" << "<expression>: using these built-in mtcontinuous-type mathematical functions:\n";
        for (const auto& pair : global_fnptrs) {
            *_os << "\t\t\"" << pair.first << "\": takes " << pair.second.second << " input";
            if  (pair.second.second != 1)
                *_os << "s";
            if (pair.second.second == 0)
                *_os << " (zero inputs for mathematical functions do require empty parentheses \"()\")";
            *_os << "\n";
        }
        *_os << "\t" << "<criterion>: which criterion to use, standard options are:\n";
        {
            auto pfactory = plugin_manager.critFactory;
            for (auto id : pfactory.availableFunctions()) {auto m = pfactory.create(id,&rec);
                m->listmeasure(_os);
                delete m;}
        }
        *_os << "\t" << "m=<measure>: which measure to use, standard options are:\n";
        {
            auto pfactory = plugin_manager.measFactory;
            for (auto id : pfactory.availableFunctions()) {auto m = pfactory.create(id,&rec);
                m->listmeasure(_os);
                delete m;}
        }
        *_os << "\t" << "z=<tally>: which tally to use, standard options are:\n";
        {
            auto pfactory = plugin_manager.tallyFactory;
            for (auto id : pfactory.availableFunctions()) {auto m = pfactory.create(id,&rec);
                m->listmeasure(_os);
                delete m;}
        }
        *_os << "\t" << "e=<set>: which set to use, standard options are:\n";
        {
            auto pfactory = plugin_manager.setFactory;
            for (auto id : pfactory.availableFunctions()) {auto m = pfactory.create(id,&rec);
                m->listmeasure(_os);
                delete m;}
        }
        *_os << "\t" << "p=<tuple>: which tuple to use, standard options are:\n";
        {
            auto pfactory = plugin_manager.tupleFactory;
            for (auto id : pfactory.availableFunctions()) {auto m = pfactory.create(id,&rec);
                m->listmeasure(_os);
                delete m;}
        }
        *_os << "\t" << "gm=<graph>: which graph to use, standard options are:\n";
        {
            auto pfactory = plugin_manager.graphFactory;
            for (auto id : pfactory.availableFunctions()) {auto m = pfactory.create(id,&rec);
                m->listmeasure(_os);
                delete m;}
        }
    }

    void addpythonfiles(std::vector<std::string>& pythonfilenames)
    {
        if (pythonfilenames.empty())
            return;
        std::string pythonaddonpath = globalcfg->configMap.dirs.python_dir;
        setthread_count( 1 );

        // py::scoped_interpreter guard{}; // won't outlast the scope

        for (auto filename : pythonfilenames)
        {
            try {
                // Note not usins ensure_path here: ipy=filename by design has no path, other than that in flagcalc.cfg, default ../python
                if (!is_pyinterpreterstarted)
                    py::initialize_interpreter();
                is_pyinterpreterstarted = true;
                py::module_ sys = py::module_::import("sys");
                if (pythonaddonpath != "")
                    sys.attr("path").attr("append")(pythonaddonpath);
                else
                    sys.attr("path").attr("append")("../python");


                auto pymodule = py::module_::import(filename.c_str());

                /*
                if (pythonaddonpath != "")
                    std::cout << "Opening Python file " << pythonaddonpath << "/" << filename << ".py...\n";
                else
                    std::cout << "Opening Python file " << "../python/" << filename << ".py...\n";
                */

                py::list method_list = py::cast<py::list>(py::eval("dir()", pymodule.attr("__dict__")));

                std::vector<std::string> methods = py::cast<std::vector<std::string>>(method_list);

                for (auto d : method_list) {

                    std::regex pattern(R"(__\w+__)");
                    std::smatch matches;

                    std::string s = py::str(d);
                    std::regex_search(s, matches, pattern);
                    if (matches.size() > 0)
                        continue;
                    if (py::isinstance<py::module_>(d))
                        continue; // not working...

                    // std::cout << " - " << std::string(py::str(d)) << "(";

                    try {
                        py::function callback_ = pymodule.attr(py::str(d));
                        py::module_ inspect_module = py::module::import("inspect");
                        py::object signature_obj = inspect_module.attr("signature")(callback_);
                        py::object parameters_dict = signature_obj.attr("parameters");
                        // Get the length of the parameters dictionary
                        auto num_params = py::len(parameters_dict); // num_params is a Py_ssize_t/long

                        pythonmethodstruct pym;

                        pym.name = py::str(d);
                        pym.m = pymodule;
                        pym.filename = filename;
                        // pym.a.t = mtcontinuous;
                        pym.a.t = mtuncast;
                        namedparams nps {};
                        namedparams ips {};

                        // std::cout << "The Python function has " << num_params << " arguments: ";
                        int i = 0;
                        int specialargumentcount = 0;
                        valms u;
                        u.t = mtuncast;
                        for (auto v : parameters_dict) {
                            std::string s = py::str(v);
                            // std::cout << s << ",";
                            if (s == "adjmatrix" || s == "dim"
                                || s == "Edges" || s == "Nonedges"
                                || s == "Neighborslist" || s == "Nonneighborslist"
                                || s == "degrees"
                                || s == "maxdegree") {
                                valms w;
                                if (s == "dim" || s == "maxdegree")
                                    w.t = mtdiscrete;
                                else if (s == "Neighborslist" || s == "Nonneighborslist"
                                    || s == "degrees")
                                    w.t = mttuple;
                                else
                                    w.t = mtset;
                                ++specialargumentcount;
                                ips.add_parameter(w.t,s);
                                }
                            if (i >= specialargumentcount)
                                nps.add_parameter(u.t, s);
                            i++;
                        }
                        // std::cout << "\b)\n";

                        pym.nps = nps;
                        pym.ips = ips;
                        pym.iidx = -1;
                        pythonmethods.push_back(pym);

                    } catch ( std::exception& e) { // need to figure out how simply to test for being a function or not
                        // also need to replace with the specific exception thrown
                        // std::cout << "\b: Ignoring " << py::str(d) << " (probably a module or otherwise not a function in Python)\n";
                    }
                }
                // py::object out = pymodule.attr("pytest")(3);
                // double res = out.cast<double>();
                // std::cout << " Hi : " << res << std::endl;

                /* if (PyGILState_Check()) {
                    std::cout << "The current C++ thread holds the GIL." << std::endl;
                } else {
                    std::cout << "The current C++ thread does NOT hold the GIL." << std::endl;
                }*/

                py::gil_scoped_release release;

            } catch (const py::error_already_set& e) {
                std::cout << "Error with Python 'ipy' feature:" << e.what() << std::endl;
                exit(1);
            }
        }

    }

    void execute(const std::vector<std::string>& args) override
    {
        std::vector<WORKSPACEINDEX_t> items {}; // a list of indices within workspace of the graph items to FP and sort

        bool takeallgraphitems = true;
        int numofitemstotake = 1;
        bool sortedbool = false;
        bool sortedverify = false;
        bool andmode = false;
        bool ormode = false;
        bool takeallsubitems = false;

        clear();
        // sentences.clear();
        // formulae.clear();

        std::vector<std::pair<std::string,std::string>> parsedargs = cmdlineparseiterationtwo(args);

        std::vector<graphitem*> flaggraphitems {};

        std::vector<FP*> fps {};
        std::vector<VERTEX_t> dims {};
        std::vector<neighbors*> nss {};
        std::vector<FP*> fpsc {};
        std::vector<VERTEX_t> dimsc {};
        std::vector<neighbors*> nssc {};
        std::vector<std::string> pythonfilenames {};


        for (VERTEX_t i = 0; i < parsedargs.size(); ++i) {
            if (parsedargs[i].first == "default" && parsedargs[i].second  == CMDLINE_ALL) {
                // please note a change in formalism, no longer requiring "all" but removing eval only one graph functionality
                takeallgraphitems = true;
                sortedbool = false;
                continue;
            }
            if (parsedargs[i].first == "default" && parsedargs[i].second  == CMDLINE_ONCE) {
                takeallgraphitems = false;
                sortedbool = false;
                continue;
            }
            if ((parsedargs[i].first == "default") && (parsedargs[i].second == CMDLINE_ENUMISOSSORTED)) {
                sortedbool = true;
                takeallgraphitems = true;
                continue;
            }
            if ((parsedargs[i].first == "default") && (parsedargs[i].second == CMDLINE_SUBOBJECTS)) {
                sortedbool = false;
                takeallgraphitems = false;
                takeallsubitems = true;
                continue;
            }


            compactcmdline ccl;
            namedparams paramnames {};
            if (parsedargs[i].first == "default")
            {
                ccl.t = "c";
                ccl.n = false;
                ccl.i = 0;
            } else
            {
                ccl = parsecompactcmdline(parsedargs[i].first);
            }

            if (ccl.t == "j") // j is a letter borrowed from cmake
            {
                int n = stoi(parsedargs[i].second);
                setthread_count( n < std::thread::hardware_concurrency() ? n : std::thread::hardware_concurrency() );
                // std::cout << "Criterion thread count: " << thread_count << "\n";
            }
            if (ccl.t == "s")
            {
                std::string s = bindformula(parsedargs[i].second,mtbool,ccl.i);
                ams a;
                a.t = measuretype::mtbool;
                auto tmp = std::make_unique<sentofcrit>(&rec,litnumps,littypes,litnames, paramnames,s);
                tmp->negated = ccl.n;
                a.a = tmp.release();
                auto it = newiteration(mtbool,ccl.i,a);
                iter.push_back(it);
                litnames.push_back(s);
                litnumps.push_back(0);
                littypes.push_back(mtbool);
                continue;
            }
            if (ccl.t == "a")
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";

                std::string s = bindformula(parsedargs[i].second,mtcontinuous,ccl.i);
                ams a;
                a.t = measuretype::mtcontinuous;
                a.a = std::make_unique<formmeas>(&rec,litnumps,littypes,litnames, paramnames, s).release();
                auto it = newiteration(mtcontinuous,ccl.i,a);
                iter.push_back(it);
                litnames.push_back(s);
                litnumps.push_back(0);
                littypes.push_back(mtcontinuous);
                continue;
            }

            if (ccl.t == "z" || ccl.t == "i") // demoting the "i" option in favor of "z"
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";

                std::string s = bindformula(parsedargs[i].second,mtdiscrete,ccl.i);
                ams a;
                a.t = measuretype::mtdiscrete;
                a.a = std::make_unique<formtally>(&rec,litnumps,littypes,litnames, paramnames, s).release();
                auto it = newiteration(mtdiscrete,ccl.i,a);
                iter.push_back(it);
                litnames.push_back(s);
                litnumps.push_back(0);
                littypes.push_back(mtdiscrete);
                continue;
            }

            if (ccl.t == "gm") // graph measure
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";

                std::string s = bindformula(parsedargs[i].second,mtgraph,ccl.i);
                ams a;
                a.t = measuretype::mtgraph;
                a.a = std::make_unique<formgraph>(&rec,litnumps,littypes,litnames, paramnames, s).release();
                auto it = newiteration(mtgraph,ccl.i,a);
                iter.push_back(it);
                litnames.push_back(s);
                litnumps.push_back(0);
                littypes.push_back(mtgraph);
                continue;
            }

            if (ccl.t == "e")
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";

                std::string s = bindformula(parsedargs[i].second,mtset,ccl.i);
                ams a;
                a.t = measuretype::mtset;
                a.a = std::make_unique<formset>(&rec,litnumps,littypes,litnames, paramnames, s).release();
                auto it = newiteration(mtset,ccl.i,a);
                iter.push_back(it);
                litnames.push_back(s);
                litnumps.push_back(0);
                littypes.push_back(mtset);
                continue;
            }

            if (ccl.t == "p")
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";

                std::string s = bindformula(parsedargs[i].second,mttuple,ccl.i);
                ams a;
                a.t = measuretype::mttuple;
                a.a = std::make_unique<formtuple>(&rec,litnumps,littypes,litnames,paramnames,s).release();
                auto it = newiteration(mttuple,ccl.i,a);
                iter.push_back(it);
                litnames.push_back(s);
                litnumps.push_back(0);
                littypes.push_back(mttuple);
                continue;
            }


            if (ccl.t == "sp") // Stored procedure
            {
                addstoredproc(parsedargs[i].second);
                continue;
            }

            if (ccl.t == "isp" || ccl.t == "ipy")
            {
                if (ccl.t == "isp") // Stored procedures from a file
                {
                    std::string path = globalcfg->configMap.dirs.storedprocedures_dir;
                    std::vector<std::string> filedata;
                    readfromfile(path, parsedargs[i].second, filedata, pythonfilenames );

                    std::vector<std::vector<std::string>> tmp {};
                    for (auto d : filedata)
                    {
                        std::vector<std::string> tmp2;
                        tmp2.clear();
                        tmp2.push_back(d);
                        tmp.push_back(tmp2);
                    }

                    for (auto t : tmp)
                        for (auto s : t)
                            addstoredproc(s);

                    // for (auto t : tmp) {
                    //    for (auto s : t)
                    //        std::cout << s << ", ";
                    //    std::cout << std::endl;
                    // }
                    // std::cout << std::endl;

                    //                exit(1);


                } else // if ccl.t == "ipy"
                {
#ifdef FLAGCALCWITHPYTHON
                    if (ccl.t == "ipy") // Python methods from a file
                    {
                        pythonfilenames.push_back(parsedargs[i].second);
                    }
                }
                if (!pythonfilenames.empty())
                    addpythonfiles(pythonfilenames); // note: may want to account for other options that add to pythonfiles
                pythonfilenames.clear();
                continue;
            }


#endif



            if (ccl.t == "c")
            {
                bool found = false;
                std::vector<std::pair<std::string,std::vector<std::string>>> parsedargs2
                            = cmdlineparseiterationthree(parsedargs[i].second);
                auto pfactory = plugin_manager.critFactory;
                auto ids = pfactory.availableFunctions();
                for (int n = 0; !found && (n < ids.size()); ++n) {
                    for (int m = 0; !found && (m < parsedargs2.size()); ++m)
                    {
                        if (parsedargs2[m].first == ids[n])
                        {
                            ams a;
                            a.t = mtbool;
                            if (lookupiter(parsedargs2[m].first) < 0)
                            {
                                auto tmp =pfactory.create(ids[n],&rec);
                                tmp->negated = ccl.n;
                                a.a = tmp;
                                iter.push_back( newiteration(mtbool,ccl.i,a));
                                litnumps.push_back(a.a->npssz);
                                littypes.push_back(mtbool);
                                litnames.push_back(parsedargs2[m].first);

                                if (!parsedargs2[m].second.empty())
                                {
                                    for (auto k = 0; k < parsedargs2[m].second.size(); ++k) {
                                        valms& slot = a.a->nps.replace_value(k, measuretype::mtbool);
                                        slot.v.bv = stoi(parsedargs2[m].second[k]);
                                    }
                                    iter[iter.size()-1]->nps = a.a->nps;
                                }
                            }
                            found = true;
                        }
                    }
                }
                if (found)
                    continue;
            }

            if (ccl.t == "m")
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";
                bool found = false;
                std::vector<std::pair<std::string,std::vector<std::string>>> parsedargs2
                            = cmdlineparseiterationthree(parsedargs[i].second);
                auto pfactory = plugin_manager.measFactory;
                auto ids = pfactory.availableFunctions();
                for (int n = 0; !found && (n < ids.size()); ++n) {
                    for (int m = 0; !found && (m < parsedargs2.size()); ++m)
                    {
                        if (parsedargs2[m].first == ids[n])
                        {
                            ams a;
                            a.t = mtcontinuous;
                            if (lookupiter(parsedargs2[m].first) < 0)
                            {
                                a.a = pfactory.create(ids[n],&rec);
                                iter.push_back( newiteration(mtcontinuous,ccl.i,a));
                                litnumps.push_back(a.a->npssz);
                                littypes.push_back(mtcontinuous);
                                litnames.push_back(parsedargs2[m].first);
                                if (!parsedargs2[m].second.empty())
                                {
                                    for (auto k = 0; k < parsedargs2[m].second.size(); ++k) {
                                        valms& slot = a.a->nps.replace_value(k, measuretype::mtbool);
                                        slot.v.bv = stoi(parsedargs2[m].second[k]);
                                    }
                                    iter[iter.size()-1]->nps = a.a->nps;
                                }
                            }
                            found = true;
                        }
                    }
                }
                if (found)
                    continue;
            }

            if (ccl.t == "t")
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";
                bool found = false;
                std::vector<std::pair<std::string,std::vector<std::string>>> parsedargs2
                            = cmdlineparseiterationthree(parsedargs[i].second);
                auto pfactory = plugin_manager.tallyFactory;
                auto ids = pfactory.availableFunctions();
                for (int n = 0; !found && (n < ids.size()); ++n) {
                    for (int m = 0; !found && (m < parsedargs2.size()); ++m)
                    {
                        if (parsedargs2[m].first == ids[n])
                        {
                            ams a;
                            a.t = mtdiscrete;
                            if (lookupiter(parsedargs2[m].first) < 0)
                            {
                                a.a = pfactory.create(ids[n],&rec);
                                iter.push_back( newiteration(mtdiscrete,ccl.i,a));
                                litnumps.push_back(a.a->npssz);
                                littypes.push_back(mtdiscrete);
                                litnames.push_back(parsedargs2[m].first);
                                if (!parsedargs2[m].second.empty())
                                {
                                    for (auto k = 0; k < parsedargs2[m].second.size(); ++k) {
                                        valms& slot = a.a->nps.replace_value(k, measuretype::mtbool);
                                        slot.v.bv = stoi(parsedargs2[m].second[k]);
                                    }
                                    iter[iter.size()-1]->nps = a.a->nps;
                                }
                            }
                            found = true;
                        }
                    }
                }
                if (found)
                    continue;
            }

            if (ccl.t == "f")
            {

                std::vector<std::string> flagv {};
                flagv.push_back(parsedargs[i].second);
                graphitem* gi = new graphitem();
                gi->g = igraphstyle({parsedargs[i].second});
                gi->ns = new neighbors(gi->g);
                gi->name = _ws->getuniquename(gi->classname) + "FLAG";
                flaggraphitems.push_back(gi);
                //_ws->items.push_back(gi);
                VERTEX_t dim = gi->ns->g->dim;
                auto fp = static_cast<FP*>(malloc(dim * sizeof(FP)));
                for (VERTEX_t j = 0; j < dim; ++j) {
                    fp[j].v=j;
                    fp[j].ns = nullptr;
                    fp[j].nscnt = dim;
                    fp[j].parent = nullptr;
                    fp[j].invert = gi->ns->degrees[j] >= static_cast<VERTEX_t>((dim + 1) / 2);
                }
                takefingerprint(gi->ns,fp,dim);

                fpsc.push_back(fp);
                nssc.push_back(gi->ns);
                dimsc.push_back(dim);

                ams a;
                a.t = mtbool;
                auto tmp = std::make_unique<legacyembedscrit>(&rec,gi->ns,fp);
                tmp->negated = ccl.n;
                a.a = tmp.release();
                auto it = newiteration(mtbool,ccl.i,a);
                iter.push_back(it);

                litnumps.push_back(a.a->npssz);
                littypes.push_back(mtbool);
                litnames.push_back(gi->name);


                // litnumps.resize(iter.size());
                // litnumps[iter.size()-1] = a.a.cs->pssz;
                // littypes.resize(iter.size());
                // littypes[iter.size()-1] = mtbool;
                // litnames.resize(iter.size());
                // litnames[iter.size()-1] = gi->name;

                continue;

            }
            if (ccl.t == "ft")
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";
                std::vector<std::string> flagv {};
                flagv.push_back(parsedargs[i].second);
                auto gi = new graphitem();
                gi->g = igraphstyle({parsedargs[i].second});
                gi->ns = new neighbors(gi->g);
                gi->name = _ws->getuniquename(gi->classname) + "FLAG";
                flaggraphitems.push_back(gi);
                //_ws->items.push_back(gi);
                VERTEX_t dim = gi->ns->g->dim;
                auto fp = static_cast<FP*>(malloc(dim * sizeof(FP)));
                for (VERTEX_t j = 0; j < dim; ++j) {
                    fp[j].v=j;
                    fp[j].ns = nullptr;
                    fp[j].nscnt = dim;
                    fp[j].parent = nullptr;
                    fp[j].invert = gi->ns->degrees[j] >= static_cast<VERTEX_t>((dim + 1) / 2);
                }
                takefingerprint(gi->ns,fp,dim);

                fpsc.push_back(fp);
                nssc.push_back(gi->ns);
                dimsc.push_back(dim);

                ams a;
                a.t = mtdiscrete;
                a.a = std::make_unique<embedstallyinternal>(&rec,gi->ns,fp).release();
                auto it = newiteration(mtdiscrete,ccl.i,a);
                iter.push_back(it);

                litnumps.push_back(a.a->npssz);
                littypes.push_back(mtdiscrete);
                litnames.push_back(gi->name);

                continue;

            }


            if (ccl.t == "is")
            {

                std::vector<std::string> filedata;
                std::string path = globalcfg->configMap.dirs.storedprocedures_dir;
                readfromfile( path, parsedargs[i].second, filedata, pythonfilenames);

                for (auto q : filedata)
                {
                    std::string s = bindformula(q,mtbool,ccl.i);
                    ams a;
                    a.t = measuretype::mtbool;
                    auto tmp = std::make_unique<sentofcrit>(&rec,litnumps,littypes,litnames, paramnames, s);
                    tmp->negated = ccl.n;
                    a.a = tmp.release();
                    auto it = newiteration(mtbool,ccl.i,a);
                    iter.push_back(it);

                    litnumps.push_back(a.a->npssz);
                    littypes.push_back(mtbool);
                    litnames.push_back(parsedargs[i].first);


                    // litnumps.resize(iter.size());
                    // litnumps[iter.size()-1] = a.a.cs->pssz;
                    // littypes.resize(iter.size());
                    // littypes[iter.size()-1] = mtbool;
                    // litnames.resize(iter.size());
                    // litnames[iter.size()-1] = parsedargs[i].second;

                }
                continue;
            }

            if (ccl.t == "ia")
            {
                if (ccl.n)
                    std::cout << "No feature to negate here\n";

                std::vector<std::string> filedata;
                std::string path = globalcfg->configMap.dirs.storedprocedures_dir;
                readfromfile( path, parsedargs[i].second, filedata, pythonfilenames);

                for (auto q : filedata)
                {
                    std::string s = bindformula(q,mtcontinuous,ccl.i);
                    ams a;
                    a.t = measuretype::mtcontinuous;
                    a.a = std::make_unique<formmeas>(&rec,litnumps,littypes,litnames,paramnames,s).release();
                    auto it = newiteration(mtcontinuous,ccl.i,a);
                    iter.push_back(it);

                    litnumps.push_back(a.a->npssz);
                    littypes.push_back(mtcontinuous);
                    litnames.push_back(parsedargs[i].second);

                    // litnumps.resize(iter.size());
                    // litnumps[iter.size()-1] = a.a.ms->pssz;
                    // littypes.resize(iter.size());
                    // littypes[iter.size()-1] = mtcontinuous;
                    // litnames.resize(iter.size());
                    // litnames[iter.size()-1] = parsedargs[i].second;

                }
                continue;

            }
            if (ccl.t == "if")
            {

                std::vector<std::string> filedata;
                std::string path = globalcfg->configMap.dirs.testgraph_dir;
                readfromfile(path, parsedargs[i].second, filedata, pythonfilenames );

                std::vector<std::vector<std::string>> tmp {};
                for (auto d : filedata)
                {
                    std::vector<std::string> tmp2;
                    tmp2.clear();
                    tmp2.push_back(d);
                    tmp.push_back(tmp2);
                }

                int n = 0;
                auto gi = new graphitem();
                while (n < tmp.size() && gi->isitemstr(tmp[n++])) {
                    gi->name = _ws->getuniquename(gi->classname) + "FLAG";
                    flaggraphitems.push_back(gi);
                    //_ws->items.push_back(gi);
                    VERTEX_t dim = gi->ns->g->dim;
                    auto fp = static_cast<FP*>(malloc(dim * sizeof(FP)));
                    for (VERTEX_t j = 0; j < dim; ++j) {
                        fp[j].v=j;
                        fp[j].ns = nullptr;
                        fp[j].nscnt = dim;
                        fp[j].parent = nullptr;
                        fp[j].invert = gi->ns->degrees[j] >= (dim+1)/2;
                    }
                    takefingerprint(gi->ns,fp,dim);

                    fps.push_back(fp);
                    nss.push_back(gi->ns);
                    dims.push_back(dim);
                    gi = new graphitem();
                }
                delete gi;

                for (VERTEX_t i = 0; i < fps.size(); ++i)
                {
                    ams a;
                    a.t = mtbool;
                    auto tmp = std::make_unique<legacyembedscrit>(&rec,nss[i],fps[i]);
                    tmp->negated = ccl.n;
                    a.a = tmp.release();
                    auto it = newiteration(mtbool,ccl.i,a);
                    iter.push_back(it);

                    litnumps.push_back(a.a->npssz);
                    littypes.push_back(mtbool);
                    litnames.push_back(gi->name);


                    // litnumps.resize(iter.size());
                    // litnumps[iter.size()-1] = a.a.cs->pssz;
                    // littypes.resize(iter.size());
                    // littypes[iter.size()-1] = mtbool;
                    // litnames.resize(iter.size());
                    // litnames[iter.size()-1] = gi->name;

                }
                continue;
           }
        }

        if (takeallsubitems)
        {
            int idx = _ws->items.size();
            while (idx > 0) {
                idx--;
                if (_ws->items[idx]->classname == "SUBOBJECT")  {
                    items.push_back(idx);
                    --numofitemstotake;

                } else {
                    //std::cout << idx << ": " << _ws->items[idx]->classname << "\n";
                }
            }
        }

        if (!takeallgraphitems && !takeallsubitems) {
            int idx = _ws->items.size();
            while (idx > 0 && (numofitemstotake > 0)) {
                idx--;
                if (_ws->items[idx]->classname == "GRAPH")  {
                    items.push_back(idx);
                    --numofitemstotake;

                } else {
                    //std::cout << idx << ": " << _ws->items[idx]->classname << "\n";
                }
            }
        } else {
            if (!takeallsubitems) {
                for (int n = 0; n < _ws->items.size(); ++n)
                {
                    if (_ws->items[n]->classname == "GRAPH") {
                        items.push_back(n);
                    }
                }
            }
        }

        if (!sortedbool && !sortedverify)
            if (items.size() == 0) {
                std::cout << "No graphs available to check criterion\n";
                return;
            }

        std::vector<neighborstype*> nslist {};
        nslist.resize(items.size());
        std::vector<graphtype*> glist {};
        glist.resize(items.size());
        // code this to run takefingerprint only once if graph 1 = graph 2


        //std::vector<bool*> res {};


        std::vector<WORKSPACEINDEX_t> eqclass {};
        if (sortedbool && !takeallsubitems) {
            if (items.size()==0) {
                std::cout << "No graphs to check criterion over\n";
                return;
            }



            eqclass.push_back(0);
            for (int m = 0; m < items.size()-1; ++m) {
                auto gi = (graphitem*)_ws->items[items[m]];
                bool found = false;
                for (int r = 0; !found && (r < gi->intitems.size()); ++r) {
                    if (gi->intitems[r]->name() == "FP") {
                        auto fpo = (fpoutcome*)gi->intitems[r];
                        if (fpo->value == 1) {
                            eqclass.push_back(m+1);
                            found = true;
                        }
                    }
                }
            }
        } else {
            eqclass.clear();
            eqclass.resize(items.size());
            for (int m = 0; m < items.size(); ++m) {
                eqclass[m] = m;
            }
        }

        for (VERTEX_t i = 0; i < eqclass.size(); ++i)
        {
            if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[i]]])) {
                nslist[i] = gi->ns;
                glist[i] = gi->g;
            } else
                std::cout << "Error dynamically casting to graphitem*\n";
        }

        if (iter.empty())
        {
            ams a;
            a.t = measuretype::mtbool;
            if (plugin_manager.critFactory.availableFunctions().size() > 0)
                a.a = plugin_manager.critFactory.create(plugin_manager.critFactory.availableFunctions()[0],&rec);
            else
            {
                std::cerr << "No criteria available to use as default\n";
                exit(-1);
            }
            iter.push_back(newiteration(mtbool,0,a));
            litnames.push_back(a.a->shortname);
            littypes.push_back(mtbool);
            litnumps.push_back(a.a->npssz);
        }

        rec.gptrs = &glist;
        rec.nsptrs = &nslist;
        rec.setsize(eqclass.size());



        if (items.size() < 1)
        {
            std::cout << "No items to check criteria and measures on\n";
            return;
        }


        bool found = false;

        std::vector<BOOL_t> todo;
        bool alltodo;
        todo.resize(eqclass.size());
        for (int m = 0; m < todo.size();++m)
            todo[m] = true;
        alltodo = true;

        std::vector<uint8_t> threadbool {};
        std::vector<LONGINT> threadint {};
        std::vector<double> threaddouble {};
        std::vector<SETITR_ptr> threadset {};
        std::vector<SETITR_ptr> threadtuple {};
        std::vector<std::string*> threadstring {};
        std::vector<neighborstype*> threadgraph {};
        std::vector<valms> threaduncast {};
        threadbool.resize(eqclass.size());
        threadint.resize(eqclass.size());
        threaddouble.resize(eqclass.size());
        threadset.resize(eqclass.size());
        threadtuple.resize(eqclass.size());
        threadstring.resize(eqclass.size());
        threadgraph.resize(eqclass.size());
        threaduncast.resize(eqclass.size());
        rec.iter = iter; // annoying hack
        for (int k = 0; k < iter.size(); ++k)
        {
            int ilookup = rec.intlookup(iter[k]->iidx);
            ams alookup = rec.lookup(iter[k]->iidx);

            if (!litnumps.empty())
                if (litnumps[k] > 0 && iter[k]->hidden)
                    continue;

            if (iter[k]->nps.size() > 0)
                continue;

            params ps;
            ps.resize(0);

//            ps.resize(iter[k]->nps.size());
//            int i = 0;
//            for (auto np : iter[k]->nps)
//                ps[i++] = np.second;

            if (alltodo)
            {
                switch (iter[k]->t) {
                    case mtbool:
                    runthreads<BOOL_t>(ilookup,ps,rec.boolrecs);
                    break;
                    case mtdiscrete:
                    runthreads<LONGINT>(ilookup,ps,rec.intrecs);
                    break;
                    case mtcontinuous:
                    runthreads<double>(ilookup,ps,rec.doublerecs);
                    break;
                    case mtset:
                    runthreads<SETITR_ptr>(ilookup,ps,rec.setrecs);
                    break;
                    case mttuple:
                    runthreads<SETITR_ptr>(ilookup,ps,rec.tuplerecs);
                    break;
                    case mtstring:
                    runthreads<std::string*>(ilookup,ps,rec.stringrecs);
                    break;
                    case mtgraph:
                    runthreads<neighborstype*>(ilookup,ps,rec.graphrecs);
                    break;
                    case mtuncast:
                    runthreads<valms>(ilookup,ps,rec.uncastrecs);
                    break;
                }
            } else
            {
                switch (iter[k]->t) {
                    case mtbool:
                    runthreadspartial<BOOL_t>(ilookup,ps,rec.boolrecs,  &todo);
                    break;
                    case mtdiscrete:
                    runthreadspartial<LONGINT>(ilookup,ps,rec.intrecs, &todo);
                    break;
                    case mtcontinuous:
                    runthreadspartial<double>(ilookup,ps,rec.doublerecs, &todo);
                    break;
                    case mtset:
                    runthreadspartial<SETITR_ptr>(ilookup,ps,rec.setrecs, &todo);
                    break;
                case mttuple:
                    runthreadspartial<SETITR_ptr>(ilookup,ps,rec.tuplerecs, &todo);
                    break;
                    case mtstring:
                    runthreadspartial<std::string*>(ilookup,ps,rec.stringrecs, &todo);
                    break;
                    case mtgraph:
                    runthreadspartial<neighborstype*>(ilookup,ps,rec.graphrecs, &todo);
                    break;
                    case mtuncast:
                    runthreadspartial<valms>(ilookup,ps,rec.uncastrecs, &todo);
                    break;
                }
            }

            switch (iter[k]->t) {
            case mtbool:

                {
                    const size_t n = eqclass.size();
                    const size_t total_work = alltodo
                        ? n
                        : static_cast<size_t>(std::count(todo.begin(), todo.begin() + n, true));

                    // Note: Ensure `threadbool` is std::vector<uint8_t> (not std::vector<bool>) to avoid bit-packing races!
                    bool finished = runthreads_impl(rec.boolrecs, total_work,
                        [&](WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx) {
                            constexpr size_t BATCH_SIZE = 16;
                            size_t local_done = 0;

                            for (WORKSPACEINDEX_t m = startidx; m < stopidx; ++m) {
                                if (!alltodo && !todo[m]) {
                                    continue;
                                }

                                threadbool[m] = rec.boolrecs.fetch(m, ilookup, ps);

                                if (++local_done == BATCH_SIZE) {
                                    rec.boolrecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                                    local_done = 0;

                                    if (rec.boolrecs.is_cancelled()) {
                                        return; // Abort worker early on Ctrl+C
                                    }
                                }
                            }

                            if (local_done > 0) {
                                rec.boolrecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                            }
                        }
                    );

                    if (!finished) {
                        return;
                        // Handle early termination (e.g., break or return early)
                    }
                    for (int m = 0; m < eqclass.size(); ++m)
                        rec.addliteralvalueb( iter[k]->iidx, m, threadbool[m]);
                    break;
                }














                // for (int m = 0; m < eqclass.size(); ++m)
                // {
                    // if (alltodo || todo[m])
                        // threadbool[m] = rec.boolrecs.fetch(m,ilookup, ps);
                // }
            case mtdiscrete:
                {

                const size_t n = eqclass.size();
                const size_t total_work = alltodo
                    ? n
                    : static_cast<size_t>(std::count(todo.begin(), todo.begin() + n, true));

                bool finished = runthreads_impl(rec.intrecs, total_work,
                    [&](WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx) {
                        constexpr size_t BATCH_SIZE = 16;
                        size_t local_done = 0;

                        for (WORKSPACEINDEX_t m = startidx; m < stopidx; ++m) {
                            if (!alltodo && !todo[m]) {
                                continue;
                            }

                            threadint[m] = rec.intrecs.fetch(m, ilookup, ps);

                            if (++local_done == BATCH_SIZE) {
                                rec.intrecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                                local_done = 0;

                                if (rec.intrecs.is_cancelled()) {
                                    return; // Abort worker early on Ctrl+C
                                }
                            }
                        }

                        if (local_done > 0) {
                            rec.intrecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                        }
                    }
                );

                if (!finished) {
                    return;
                    // Handle early termination (e.g., break or return early)
                }
                    for (int m = 0; m < eqclass.size(); ++m)
                        rec.addliteralvaluei( iter[k]->iidx, m, threadint[m]);
                    break;
            }
















                for (int m = 0; m < eqclass.size(); ++m)
                {
                    if (alltodo || todo[m])
                        threadint[m] = rec.intrecs.fetch(m,ilookup, ps);
                }
                case mtcontinuous:
                if (iter[k]->t == mtcontinuous)
                {
                    const size_t n = eqclass.size();
                    const size_t total_work = alltodo
                        ? n
                        : static_cast<size_t>(std::count(todo.begin(), todo.begin() + n, true));

                    bool finished = runthreads_impl(rec.doublerecs, total_work,
                        [&](WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx) {
                            constexpr size_t BATCH_SIZE = 16;
                            size_t local_done = 0;

                            for (WORKSPACEINDEX_t m = startidx; m < stopidx; ++m) {
                                if (!alltodo && !todo[m]) {
                                    continue;
                                }

                                threadint[m] = rec.doublerecs.fetch(m, ilookup, ps);

                                if (++local_done == BATCH_SIZE) {
                                    rec.doublerecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                                    local_done = 0;

                                    if (rec.doublerecs.is_cancelled()) {
                                        return; // Abort worker early on Ctrl+C
                                    }
                                }
                            }

                            if (local_done > 0) {
                                rec.doublerecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                            }
                        }
                    );

                    if (!finished) {
                        return;
                        // Handle early termination (e.g., break or return early)
                    }
                    for (int m = 0; m < eqclass.size(); ++m)
                        rec.addliteralvalued( iter[k]->iidx, m, threaddouble[m]);
                    break;
                }





                // for (int m = 0; m < eqclass.size(); ++m)
                // {
                    // if (alltodo || todo[m])
                        // threaddouble[m] = rec.doublerecs.fetch(m,ilookup, ps);
                // }
                // for (int m = 0; m < eqclass.size(); ++m)
                    // rec.addliteralvalued( iter[k]->iidx, m, threaddouble[m]);
                // break;
                    case mtset:
                        {
                            const size_t n = eqclass.size();
                            const size_t total_work = alltodo
                                ? n
                                : static_cast<size_t>(std::count(todo.begin(), todo.begin() + n, true));

                            bool finished = runthreads_impl(rec.setrecs, total_work,
                                [&](WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx) {
                                    constexpr size_t BATCH_SIZE = 16;
                                    size_t local_done = 0;

                                    for (WORKSPACEINDEX_t m = startidx; m < stopidx; ++m) {
                                        if (!alltodo && !todo[m]) {
                                            continue;
                                        }

                                        threadset[m] = rec.setrecs.fetch(m, ilookup, ps);

                                        if (++local_done == BATCH_SIZE) {
                                            rec.setrecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                                            local_done = 0;

                                            if (rec.setrecs.is_cancelled()) {
                                                return; // Abort worker early on Ctrl+C
                                            }
                                        }
                                    }

                                    if (local_done > 0) {
                                        rec.setrecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                                    }
                                }
                            );

                            if (!finished) {
                                return;
                                // Handle early termination (e.g., break or return early)
                            }
                            for (int m = 0; m < eqclass.size(); ++m)
                                rec.addliteralvalues( iter[k]->iidx, m, threadset[m]);
                            break;
                        }
                for (int m = 0; m < eqclass.size(); ++m)
                {
                    if (alltodo || todo[m]) {
                        auto fetched = std::move(rec.setrecs.fetch(m, ilookup, ps));
                        threadset[m] = std::move(fetched);
                    }
                }
                for (int m = 0; m < eqclass.size(); ++m)
                    if (alltodo || todo[m])
                        rec.addliteralvalues(iter[k]->iidx, m, threadset[m] ? std::move(threadset[m]) : nullptr);

                        // rec.addliteralvalues(iter[k]->iidx, m, std::move(threadset[m]));
                break;






                /*

                for (int m = 0; m < eqclass.size(); ++m)
                {
                    if (alltodo || todo[m])
                        threadset[m] = rec.setrecs.fetch(m,ilookup, ps);
                }
                for (int m = 0; m < eqclass.size(); ++m)
                    if (alltodo || todo[m])
                        rec.addliteralvalues( iter[k]->iidx, m, threadset[m]);
                break; */

                            case mttuple:
                                {
                                    const size_t n = eqclass.size();
                                    const size_t total_work = alltodo
                                        ? n
                                        : static_cast<size_t>(std::count(todo.begin(), todo.begin() + n, true));

                                    bool finished = runthreads_impl(rec.tuplerecs, total_work,
                                        [&](WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx) {
                                            constexpr size_t BATCH_SIZE = 16;
                                            size_t local_done = 0;

                                            for (WORKSPACEINDEX_t m = startidx; m < stopidx; ++m) {
                                                if (!alltodo && !todo[m]) {
                                                    continue;
                                                }

                                                threadtuple[m] = rec.tuplerecs.fetch(m, ilookup, ps);

                                                if (++local_done == BATCH_SIZE) {
                                                    rec.tuplerecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                                                    local_done = 0;

                                                    if (rec.tuplerecs.is_cancelled()) {
                                                        return; // Abort worker early on Ctrl+C
                                                    }
                                                }
                                            }

                                            if (local_done > 0) {
                                                rec.tuplerecs.completed.fetch_add(local_done, std::memory_order_relaxed);
                                            }
                                        }
                                    );

                                    if (!finished) {
                                        return;
                                        // Handle early termination (e.g., break or return early)
                                    }
                                    for (int m = 0; m < eqclass.size(); ++m)
                                        rec.addliteralvaluet( iter[k]->iidx, m, threadtuple[m]);
                                    break;
                                }


                // for (int m = 0; m < eqclass.size(); ++m)
                // {
                    // if (alltodo || todo[m]) {
                        // const auto& fetched = rec.tuplerecs.fetch(m, ilookup, ps);
                        // threadtuple[m] = fetched ? fetched : nullptr;
                    // }
                // }
                // for (int m = 0; m < eqclass.size(); ++m)
                    // if (alltodo || todo[m])
                        // rec.addliteralvaluet(iter[k]->iidx, m, std::move(threadtuple[m]));
                // break;

                /*
                for (int m = 0; m < eqclass.size(); ++m)
                {
                    if (alltodo || todo[m])
                        threadtuple[m] = rec.tuplerecs.fetch(m,ilookup, ps);
                }
                for (int m = 0; m < eqclass.size(); ++m)
                    if (alltodo || todo[m])
                        rec.addliteralvaluet( iter[k]->iidx, m, threadtuple[m]);
                break;*/



                case mtstring:
                for (int m = 0; m < eqclass.size(); ++m)
                {
                    if (alltodo || todo[m])
                        threadstring[m] = rec.stringrecs.fetch(m,ilookup, ps);
                }
                for (int m = 0; m < eqclass.size(); ++m)
                    rec.addliteralvaluer( iter[k]->iidx, m, threadstring[m]);
                break;
                case mtgraph:
                for (int m = 0; m < eqclass.size(); ++m)
                {
                    if (alltodo || todo[m])
                        threadgraph[m] = rec.graphrecs.fetch(m,ilookup, ps);
                }
                for (int m = 0; m < eqclass.size(); ++m)
                    rec.addliteralvalueg( iter[k]->iidx, m, threadgraph[m]);
                break;
                case mtuncast:
                    for (int m = 0; m < eqclass.size(); ++m)
                    {
                        if (alltodo || todo[m])
                            threaduncast[m] = rec.uncastrecs.fetch(m,ilookup, ps);
                    }
                    for (int m = 0; m < eqclass.size(); ++m)
                        rec.addliteralvalueu( iter[k]->iidx, m, threaduncast[m]);
                    break;
            }

            if (iter[k]->hidden)
                continue;

            switch (iter[k]->t)
            {
            case mtbool:
                {
                    if (alookup.a) {
                        auto* alookupa = static_cast<crit*>(alookup.a);
                        auto wi = new checkbooleanitem<BOOL_t>(*alookupa);

                        populatewi<uint8_t>(_ws, wi, threadbool,  items, eqclass,
                            glist, nslist, todo );
                        for (int m = 0; m < eqclass.size(); ++m)
                        {
                            if (todo[m])
                            {
                                if (takeallsubitems)
                                {
                                    // auto gi = (graphitem*)_ws->items[items[eqclass[m]]];
                                    if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[m]]]))
                                    {
                                        gi->boolitems.push_back(new ameasoutcome<BOOL_t>(alookupa,gi,threadbool[m]));
                                        wi->gnames[m] = gi->name;
                                        wi->last = k+1 == iter.size();
                                    }
                                    else
                                    {
                                        std::cout << "Dynamic cast error to graphitem*\n";
                                    }
                                } else
                                {
                                    // auto gi = (graphitem*)_ws->items[items[eqclass[m]]];
                                    if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[m]]]))
                                    {
                                        gi->boolitems.push_back(new ameasoutcome<BOOL_t>(alookupa,gi,threadbool[m]));
                                        wi->gnames[m] = gi->name;
                                        wi->last = k+1 == iter.size();
                                    }
                                    else
                                    {
                                        std::cout << "Dynamic cast error to graphitem*\n";
                                    }
                                }
                            }
                        }
                    }
                    break;

                }
            case mtdiscrete:
                {
                    if (alookup.a) {
                        auto* alookupa = static_cast<tally*>(alookup.a);
                        auto wi = new checkdiscreteitem<LONGINT>(*alookupa);
                        populatewi<LONGINT>(_ws, wi, threadint,  items, eqclass,
                            glist, nslist, todo );
                        for (int m = 0; m < eqclass.size(); ++m)
                        {
                            if (todo[m])
                            {
                                // auto gi = (graphitem*)_ws->items[items[eqclass[m]]];
                                if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[m]]]))
                                {
                                    gi->intitems.push_back(new ameasoutcome<LONGINT>(alookupa,gi,threadint[m]));
                                    wi->gnames[m] = gi->name;
                                }
                                else
                                {
                                    std::cout << "Dynamic cast error to graphitem*\n";
                                }
                            }
                        }

                    }
                    break;
                }
            case mtcontinuous:
                {
                    if (alookup.a) {
                        auto* alookupa = static_cast<meas*>(alookup.a);
                        auto wi = new checkcontinuousitem<double>(*alookupa);
                        populatewi<double>(_ws, wi, threaddouble,  items, eqclass,
                            glist, nslist, todo );
                        for (int m = 0; m < eqclass.size(); ++m)
                        {
                            if (todo[m])
                            {
                                // auto gi = (graphitem*)_ws->items[items[eqclass[m]]];
                                if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[m]]]))
                                {
                                    gi->doubleitems.push_back(new ameasoutcome<double>(alookupa,gi,threaddouble[m]));
                                    wi->gnames[m] = gi->name;
                                }
                                else
                                {
                                    std::cout << "Dynamic cast error to graphitem*\n";
                                }
                            }
                        }

                    }
                    break;
                }
            case mtset:
                {
                    if (alookup.a) {
                        auto* alookupa = static_cast<set*>(alookup.a);
                        auto wi = new checksetitem<SETITR_ptr>(*alookupa);
                        populatewi<SETITR_ptr>(_ws, wi, threadset,  items, eqclass,
                            glist, nslist, todo );
                        for (int m = 0; m < eqclass.size(); ++m)
                        {
                            if (todo[m])
                            {
                                if (auto* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[m]]]))
                                {

                                    gi->setitems.push_back(new setoutcome<SETITR_ptr>(alookupa,gi,threadset[m]));
                                    wi->gnames[m] = gi->name;
                                }
                                else
                                {
                                    std::cout << "Dynamic cast error to graphitem*\n";
                                }
                            }
                        }

                        // SPECIAL TREATMENT FOR TYPE "e" MTSET:

                        if (!takeallgraphitems)
                        {
                            auto itr = threadset[0]->getitrpos(false);
                            bool all = true;
                            while (!itr.ended() && all)
                                all = all && itr.getnext().t == mtgraph;
                            lastbin.prefix = cmdlineoption();
                            lastbin.inc();
                            if (all)
                            {
                                itr.reset();
                                int n = 0;
                                while (!itr.ended())
                                {
                                    auto ns = itr.getnext().v.nsv;
                                    auto wig = new graphitem;
                                    wig->g = new graphtype(ns->g->dim);
                                    copygraph(ns->g,wig->g);
                                    wig->ns = new neighborstype(wig->g);
                                    // wig->g = ns->g;
                                    // wig->ns = ns;
                                    wig->name = lastbin.name + "." + std::to_string(n);
                                    wig->bin = lastbin;
                                    // gv[i]->vertexlabels = vertexlabels;
                                    // vertexlabels: can copy code ll 907ff from feature.h here, but will slow down quite a bit
                                    _ws->items.push_back( wig );
                                    n++;
                                }
                            }
                            // delete itr;
                        }


                        // ... END SPECIAL TREATMENT
                    }
                    break;
                }
            case mttuple:
            {
                if (alookup.a)
                {
                    auto* alookupa = static_cast<set*>(alookup.a);
                    auto wi = new checktupleitem<SETITR_ptr>(*alookupa);
                    populatewi(_ws, wi, threadtuple,  items, eqclass,
                        glist, nslist, todo );
                    for (int m = 0; m < eqclass.size(); ++m)
                    {
                        if (todo[m])
                        {
                            // auto gi = (graphitem*)_ws->items[items[eqclass[m]]];
                            if (auto* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[m]]]))
                            {
                                gi->tupleitems.push_back(new tupleoutcome<SETITR_ptr>(alookupa,gi,std::move(threadtuple[m])));
                                wi->gnames[m] = gi->name;
                            }
                            else
                            {
                                std::cout << "Dynamic cast error to graphitem*\n";
                            }
                        }
                    }
                }
                break;
            }
            case mtstring:
            {
                if (alookup.a)
                {
                    auto* alookupa = static_cast<strmeas*>(alookup.a);
                    auto wi = new checkstringitem<std::string*>(*alookupa);
                    populatewi<std::string*>(_ws, wi, threadstring,  items, eqclass,
                        glist, nslist, todo );
                    for (int m = 0; m < eqclass.size(); ++m)
                    {
                        if (todo[m])
                        {
                            if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[m]]]))
                            {
                                gi->stringitems.push_back(new stringoutcome<std::string*>(alookupa,gi,threadstring[m]));
                                wi->gnames[m] = gi->name;
                            }
                            else
                            {
                                std::cout << "Dynamic cast error to graphitem*\n";
                            }
                        }
                    }
                }
                break;
            }
            case mtgraph:
            {
                if (alookup.a)
                {
                    auto* alookupa = static_cast<gmeas*>(alookup.a);
                    auto wi = new checkgraphitem<neighborstype*>(*alookupa);
                    populatewi<neighborstype*>(_ws, wi, threadgraph,  items, eqclass,
                        glist, nslist, todo );
                    for (int m = 0; m < eqclass.size(); ++m)
                    {
                        if (todo[m])
                        {
                            if (graphitem* gi = dynamic_cast<graphitem*>(_ws->items[items[eqclass[m]]]))
                            {
                                gi->graphitems.push_back(new gmeasoutcome<neighborstype*>(alookupa,gi,threadgraph[m]));
                                wi->gnames[m] = gi->name;
                            }
                            else
                            {
                                std::cout << "Dynamic cast error to graphitem*\n";
                            }
                        }
                    }
                }
                break;
            }
            }

            if (k+1 < iter.size()) {
                int nextnonhidden = k+1;
                while (nextnonhidden < iter.size() && iter[nextnonhidden]->hidden)
                    ++nextnonhidden;
                if (nextnonhidden < iter.size() && iter[nextnonhidden]->round > iter[k]->round)
                {
                    switch (iter[k]->t) {
                    case mtbool:
                        for (int m = 0; m < threadbool.size();++m)
                            todo[m] = todo[m] && threadbool[m];
                         break;
                    case mtdiscrete:
                        for (int m = 0; m < threadint.size();++m)
                            todo[m] = todo[m] && (threadint[m] != 0);
                        break;
                    case mtcontinuous:
                        for (int m = 0; m < threaddouble.size();++m)
                            todo[m] = todo[m] && (abs(threaddouble[m]) > ABSCUTOFF);
                        break;
                    case mtset:
                        for (int m = 0; m < threadset.size(); ++m)
                            todo[m] = todo[m] && threadset[m]->getsize()>0;
                        break;
                    case mttuple:
                        for (int m = 0; m < threadtuple.size(); ++m)
                            todo[m] = todo[m] && threadtuple[m]->getsize()>0;
                        break;
                    case mtstring:
                        for (int m = 0; m < threadstring.size(); ++m)
                            todo[m] = todo[m] && threadstring[m]->size() > 0;
                        break;
                    case mtgraph:
                        for (int m = 0; m < threadgraph.size(); ++m)
                            todo[m] = todo[m] && threadgraph[m]->g->dim>0;
                        break;
                    }
                    alltodo = false;
                }
            }
        }


        for (VERTEX_t i = 0; i < fps.size(); ++i) {
            freefps(fps[i],dims[i]);
            free(fps[i]);
        }
        for (VERTEX_t i = 0; i < fpsc.size(); ++i) {
            freefps(fpsc[i],dimsc[i]);
            free(fpsc[i]);
        }

        for (auto gi : flaggraphitems)
            _ws->items.push_back(gi);

        for (auto i : iter)
            delete i;
        iter.clear();


    }
};



#endif //FLAGCALC_FEATURE_A_H