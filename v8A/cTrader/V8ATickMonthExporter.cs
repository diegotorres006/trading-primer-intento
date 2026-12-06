// cTrader Automate cBot. Deliberately exports ONE DEVELOPMENT month per run.
// It never writes a tick at or after 2024-01-01T00:00:00Z.
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using cAlgo.API;
using IOFile = System.IO.File;
using IOFileInfo = System.IO.FileInfo;
using IODirectory = System.IO.Directory;
using IOPath = System.IO.Path;
using IOStreamWriter = System.IO.StreamWriter;

namespace cAlgo.Robots
{
    [Robot(TimeZone = TimeZones.UTC, AccessRights = AccessRights.FullAccess)]
    public class V8ATickMonthExporter : Robot
    {
        private static readonly DateTime DevelopmentStartUtc = new DateTime(2016, 1, 1, 0, 0, 0, DateTimeKind.Utc);
        private static readonly DateTime DevelopmentEndExclusiveUtc = new DateTime(2024, 1, 1, 0, 0, 0, DateTimeKind.Utc);
        private const string CsvHeader = "timestamp_utc,sequence_in_timestamp,bid,ask";
        private const string PriceFormat = "0.#################";

        [Parameter("Target year (DEVELOPMENT)", DefaultValue = 2023, MinValue = 2016, MaxValue = 2023)]
        public int TargetYear { get; set; }

        [Parameter("Target month (UTC)", DefaultValue = 12, MinValue = 1, MaxValue = 12)]
        public int TargetMonth { get; set; }

        [Parameter("Output root", DefaultValue = @"C:\\cTraderLogs\\v8A\\tick_data")]
        public string OutputRoot { get; set; }

        [Parameter("Max history load calls", DefaultValue = 10000, MinValue = 1)]
        public int MaxHistoryLoadCalls { get; set; }

        protected override void OnStart()
        {
            try
            {
                if (!string.Equals(SymbolName, "EURUSD", StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException("Attach this cBot only to the exact EURUSD symbol. Current: " + SymbolName);

                var monthStart = new DateTime(TargetYear, TargetMonth, 1, 0, 0, 0, DateTimeKind.Utc);
                var monthEnd = monthStart.AddMonths(1);
                if (monthStart < DevelopmentStartUtc || monthEnd > DevelopmentEndExclusiveUtc)
                    throw new InvalidOperationException("Hard DEVELOPMENT guard rejected requested month.");

                var ticks = MarketData.GetTicks(SymbolName);
                var calls = 0;
                while (ticks.Count == 0 || ToUtc(ticks[0].Time) > monthStart)
                {
                    if (++calls > MaxHistoryLoadCalls)
                        throw new InvalidOperationException("MaxHistoryLoadCalls reached before target month; no CSV was written.");
                    var added = ticks.LoadMoreHistory();
                    if (added <= 0)
                        throw new InvalidOperationException("Server history ended before target month; no CSV was written.");
                }

                ExportMonth(ticks, monthStart, monthEnd, calls);
            }
            catch (Exception ex)
            {
                Print("V8A export FAILED: {0}", ex);
            }
            finally
            {
                Stop();
            }
        }

        private void ExportMonth(Ticks ticks, DateTime monthStart, DateTime monthEnd, int historyLoadCalls)
        {
            var monthDirectory = IOPath.Combine(OutputRoot, "EURUSD", "year=" + monthStart.Year.ToString(CultureInfo.InvariantCulture), "month=" + monthStart.Month.ToString("00", CultureInfo.InvariantCulture));
            IODirectory.CreateDirectory(monthDirectory);
            var stem = "EURUSD_ticks_" + monthStart.ToString("yyyy_MM", CultureInfo.InvariantCulture);
            var csvPath = IOPath.Combine(monthDirectory, stem + ".csv");
            var partialPath = csvPath + ".partial";
            var auditPath = IOPath.Combine(monthDirectory, stem + ".audit.json");
            if (IOFile.Exists(csvPath) || IOFile.Exists(partialPath))
                throw new IOException("Refusing to overwrite existing output: " + csvPath);

            long written = 0, repeatedTimestamps = 0, exactConsecutiveDuplicates = 0, invalidBidAsk = 0, invertedQuotes = 0, rejected2024Plus = 0;
            long maxGapTicks = 0, minPositiveIncrementTicks = long.MaxValue;
            DateTime? first = null, last = null, previousTime = null;
            double previousBid = 0, previousAsk = 0;
            var previousSequence = -1;
            var peakWorkingSet = Process.GetCurrentProcess().WorkingSet64;

            using (var writer = new IOStreamWriter(partialPath, false, new UTF8Encoding(false), 1024 * 1024))
            {
                writer.NewLine = "\n";
                writer.WriteLine(CsvHeader);
                for (var i = 0; i < ticks.Count; i++)
                {
                    var tick = ticks[i]; // API collection order is intentionally preserved; no sorting.
                    var time = ToUtc(tick.Time);
                    if (time < monthStart)
                        continue;
                    if (time >= DevelopmentEndExclusiveUtc)
                    {
                        rejected2024Plus++;
                        continue; // hard write guard, independent of target month.
                    }
                    if (time >= monthEnd)
                        continue;

                    if (previousTime.HasValue && time < previousTime.Value)
                        throw new InvalidDataException("API supplied non-monotonic timestamp; CSV is rejected.");

                    var sequence = previousTime.HasValue && time == previousTime.Value ? previousSequence + 1 : 0;
                    if (sequence > 0) repeatedTimestamps++;
                    if (!IsFinitePositive(tick.Bid) || !IsFinitePositive(tick.Ask)) invalidBidAsk++;
                    if (tick.Ask < tick.Bid) invertedQuotes++;
                    if (invalidBidAsk != 0 || invertedQuotes != 0)
                        throw new InvalidDataException("Invalid Bid/Ask encountered; no corrected CSV is accepted.");

                    if (previousTime.HasValue)
                    {
                        var gap = time.Ticks - previousTime.Value.Ticks;
                        if (gap > maxGapTicks) maxGapTicks = gap;
                        if (gap > 0 && gap < minPositiveIncrementTicks) minPositiveIncrementTicks = gap;
                        if (time == previousTime.Value && tick.Bid == previousBid && tick.Ask == previousAsk) exactConsecutiveDuplicates++;
                    }

                    writer.Write(time.ToString("yyyy-MM-dd'T'HH:mm:ss.fffffff'Z'", CultureInfo.InvariantCulture));
                    writer.Write(','); writer.Write(sequence.ToString(CultureInfo.InvariantCulture));
                    writer.Write(','); writer.Write(tick.Bid.ToString(PriceFormat, CultureInfo.InvariantCulture));
                    writer.Write(','); writer.WriteLine(tick.Ask.ToString(PriceFormat, CultureInfo.InvariantCulture));
                    first = first ?? time; last = time; previousTime = time; previousBid = tick.Bid; previousAsk = tick.Ask; previousSequence = sequence; written++;
                    if ((written & 8191) == 0) peakWorkingSet = Math.Max(peakWorkingSet, Process.GetCurrentProcess().WorkingSet64);
                }
            }

            if (written == 0) { IOFile.Delete(partialPath); throw new InvalidDataException("No ticks for requested month; no CSV accepted."); }
            IOFile.Move(partialPath, csvPath);
            var bytes = new IOFileInfo(csvPath).Length;
            var sha256 = Sha256(csvPath);
            IOFile.WriteAllText(auditPath, AuditJson(monthStart, monthEnd, ticks.Count, historyLoadCalls, written, first.Value, last.Value, repeatedTimestamps, exactConsecutiveDuplicates, maxGapTicks, minPositiveIncrementTicks, rejected2024Plus, bytes, sha256, peakWorkingSet), new UTF8Encoding(false));
            var manifestPath = IOPath.Combine(OutputRoot, "EURUSD", "manifest_v8a_ticks_test_" + monthStart.ToString("yyyy_MM", CultureInfo.InvariantCulture) + ".json");
            IOFile.WriteAllText(manifestPath, TestManifestJson(csvPath, auditPath, monthStart, monthEnd, written, bytes, sha256), new UTF8Encoding(false));
            Print("V8A month exported: {0}; rows={1}; sha256={2}", csvPath, written, sha256);
        }

        private static DateTime ToUtc(DateTime value) => value.Kind == DateTimeKind.Utc ? value : DateTime.SpecifyKind(value, DateTimeKind.Utc);
        private static bool IsFinitePositive(double value) => !double.IsNaN(value) && !double.IsInfinity(value) && value > 0;
        private static string Sha256(string path) { using (var sha = SHA256.Create()) using (var stream = IOFile.OpenRead(path)) return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant(); }
        private string AuditJson(DateTime start, DateTime end, int ticksLoadedInCollection, int loadCalls, long written, DateTime first, DateTime last, long repeated, long consecutiveDuplicate, long maxGap, long minIncrement, long rejected2024, long bytes, string sha, long peakRam) =>
            "{\n" +
            "  \"specification\": \"TICK_EXPORT_SPEC_V8A.md (storage revision 2026-09-14)\",\n" +
            "  \"symbol\": \"" + SymbolName + "\",\n" +
            "  \"source_server\": \"TO_VERIFY_DURING_EXPORT\",\n" +
            "  \"event_type\": \"QUOTE_BID_ASK\",\n" +
            "  \"api_tick_type\": null,\n" +
            "  \"timezone\": \"UTC\",\n" +
            "  \"timestamp_format\": \"yyyy-MM-ddTHH:mm:ss.fffffffZ\",\n" +
            "  \"requested_start_utc\": \"" + Iso(start) + "\", \"requested_end_exclusive_utc\": \"" + Iso(end) + "\",\n" +
            "  \"ticks_loaded_in_api_collection\": " + ticksLoadedInCollection + ", \"history_load_calls\": " + loadCalls + ",\n" +
            "  \"ticks_written\": " + written + ", \"first_timestamp_utc\": \"" + Iso(first) + "\", \"last_timestamp_utc\": \"" + Iso(last) + "\",\n" +
            "  \"repeated_timestamps\": " + repeated + ", \"exact_consecutive_duplicates\": " + consecutiveDuplicate + ",\n" +
            "  \"max_gap_ticks_100ns\": " + maxGap + ", \"min_positive_increment_100ns\": " + (minIncrement == long.MaxValue ? "null" : minIncrement.ToString(CultureInfo.InvariantCulture)) + ",\n" +
            "  \"rejected_ticks_2024_plus\": " + rejected2024 + ", \"csv_bytes\": " + bytes + ", \"csv_sha256\": \"" + sha + "\",\n" +
            "  \"peak_working_set_bytes_approx\": " + peakRam + "\n}";
        private static string Iso(DateTime value) => value.ToString("yyyy-MM-dd'T'HH:mm:ss.fffffff'Z'", CultureInfo.InvariantCulture);
        private string TestManifestJson(string csvPath, string auditPath, DateTime start, DateTime end, long rows, long bytes, string sha) =>
            "{\n  \"kind\": \"single-month DEVELOPMENT test; not full export manifest\",\n  \"symbol\": \"" + SymbolName + "\",\n  \"source_server\": \"TO_VERIFY_DURING_EXPORT\",\n  \"timezone\": \"UTC\",\n  \"timestamp_precision\": \"see audit min_positive_increment_100ns\",\n  \"event_type\": \"QUOTE_BID_ASK\",\n  \"api_tick_type\": null,\n  \"requested_start_utc\": \"" + Iso(start) + "\", \"requested_end_exclusive_utc\": \"" + Iso(end) + "\",\n  \"file\": \"" + csvPath.Replace("\\", "\\\\") + "\", \"audit\": \"" + auditPath.Replace("\\", "\\\\") + "\",\n  \"rows\": " + rows + ", \"bytes\": " + bytes + ", \"sha256\": \"" + sha + "\"\n}";
    }
}
